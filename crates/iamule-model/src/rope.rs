//! Rotary position embedding, computed for the positions of each call: there
//! is no table for a fixed context, so any position the model accepts works.
//! Angles match candle's `RotaryEmbedding` table (one f32 position times one
//! inverse-frequency f32), so the bits match.

use std::sync::{Mutex, PoisonError};

use candle_core::{DType, Device, Result, Tensor, bail};

use crate::positions::Positions;

/// YaRN as llama.cpp applies it to a model trained with it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Yarn {
    pub(crate) factor: f32,
    pub(crate) original_context: usize,
    pub(crate) beta_fast: f32,
    pub(crate) beta_slow: f32,
}

/// Inverse frequencies with YaRN's ramp: pairs rotating faster than `beta_fast`
/// turns over the original context keep their frequency, pairs slower than
/// `beta_slow` are divided by `factor`, and those in between are mixed
/// (`rope_yarn` and `ggml_rope_yarn_corr_dims` in llama.cpp b12835).
fn yarn_inv_freq(head_dim: usize, theta: f32, yarn: Yarn) -> Vec<f32> {
    let corr = |turns: f32| {
        head_dim as f32 * (yarn.original_context as f32 / (turns * std::f32::consts::TAU)).ln()
            / (2.0 * theta.ln())
    };
    let low = corr(yarn.beta_fast).floor().max(0.0);
    let high = corr(yarn.beta_slow).ceil().min(head_dim as f32 - 1.0);
    (0..head_dim / 2)
        .map(|pair| {
            let extrapolated = theta.powf(-(2.0 * pair as f32) / head_dim as f32);
            let ramp = 1.0 - ((pair as f32 - low) / (high - low).max(0.001)).clamp(0.0, 1.0);
            extrapolated / yarn.factor * (1.0 - ramp) + extrapolated * ramp
        })
        .collect()
}

/// `head_dim` is the width that rotates: a whole head in Qwen, the part of
/// a head that carries the position in `deepseek2`.
pub(crate) struct Rope {
    /// `1 / theta^(i / head_dim)` for even `i`, shape (1, head_dim / 2).
    inv_freq: Tensor,
    /// Factor on cosine and sine (YaRN stretches the rotated vector); 1 otherwise.
    mscale: f32,
    /// M-RoPE: the pairs of `[t, h, w]`; `None` turns every pair with one position.
    sections: Option<[usize; 3]>,
    /// Every block asks for the same angles at one position while decoding a
    /// single token. Only the last pair is kept: the conversation grows, and
    /// a history of angles would spend VRAM for no gain.
    single: Mutex<Option<(u32, DType, Tensor, Tensor)>>,
}

impl Rope {
    pub(crate) fn new(head_dim: usize, theta: f64, device: &Device) -> Result<Self> {
        let inv_freq: Vec<f32> = (0..head_dim)
            .step_by(2)
            .map(|i| 1f32 / theta.powf(i as f64 / head_dim as f64) as f32)
            .collect();
        Self::from_inv_freq(inv_freq, 1.0, device)
    }

    /// RoPE for a model trained with YaRN, as llama.cpp applies it.
    pub(crate) fn yarn(head_dim: usize, theta: f64, yarn: Yarn, device: &Device) -> Result<Self> {
        let inv_freq = yarn_inv_freq(head_dim, theta as f32, yarn);
        Self::from_inv_freq(inv_freq, 1.0 + 0.1 * yarn.factor.ln(), device)
    }

    fn from_inv_freq(inv_freq: Vec<f32>, mscale: f32, device: &Device) -> Result<Self> {
        let half = inv_freq.len();
        Ok(Self {
            inv_freq: Tensor::from_vec(inv_freq, (1, half), device)?,
            mscale,
            sections: None,
            single: Mutex::new(None),
        })
    }

    /// M-RoPE: `[t, h, w]` pairs, as `rope.dimension_sections` gives them.
    pub(crate) fn with_sections(mut self, sections: [usize; 3]) -> Result<Self> {
        let pairs = self.inv_freq.dim(1)?;
        if sections.iter().sum::<usize>() != pairs {
            bail!("RoPE sections {sections:?} do not add up to {pairs} pairs");
        }
        self.sections = Some(sections);
        Ok(self)
    }

    /// Like `new`, with each pair's angle divided by `factors[i]` (llama.cpp's
    /// `rope_freqs`): a factor of 1e30 leaves that pair unrotated.
    pub(crate) fn with_factors(
        head_dim: usize,
        theta: f64,
        factors: &[f32],
        device: &Device,
    ) -> Result<Self> {
        if factors.len() != head_dim / 2 {
            bail!(
                "{} RoPE factors for a head of {head_dim}: expected {}",
                factors.len(),
                head_dim / 2
            );
        }
        let inv_freq: Vec<f32> = (0..head_dim)
            .step_by(2)
            .zip(factors)
            .map(|(i, factor)| 1f32 / theta.powf(i as f64 / head_dim as f64) as f32 / factor)
            .collect();
        let half = inv_freq.len();
        Ok(Self {
            inv_freq: Tensor::from_vec(inv_freq, (1, half), device)?,
            mscale: 1.0,
            sections: None,
            single: Mutex::new(None),
        })
    }

    /// Rotates `x` alone (batch, heads, positions, head_dim), as `apply` does
    /// `q`: for a layer that has no key of its own to rotate.
    pub(crate) fn apply_one(&self, x: &Tensor, offset: usize) -> Result<Tensor> {
        let (cos, sin) = self.cos_sin(x, &Positions::Run(offset as u32))?;
        candle_nn::rotary_emb::rope(&x.contiguous()?, &cos, &sin)
    }

    /// Rotates `q` and `k` (batch, heads, positions, head_dim) from `offset`,
    /// each value with the one half a head away (Qwen).
    pub(crate) fn apply(&self, q: &Tensor, k: &Tensor, offset: usize) -> Result<(Tensor, Tensor)> {
        self.apply_at(q, k, &Positions::Run(offset as u32))
    }

    /// Like `apply`, with the rows at `positions`.
    pub(crate) fn apply_at(
        &self,
        q: &Tensor,
        k: &Tensor,
        positions: &Positions,
    ) -> Result<(Tensor, Tensor)> {
        let (cos, sin) = self.cos_sin(q, positions)?;
        Ok((
            candle_nn::rotary_emb::rope(&q.contiguous()?, &cos, &sin)?,
            candle_nn::rotary_emb::rope(&k.contiguous()?, &cos, &sin)?,
        ))
    }

    /// Rotates only the first `width` values of every head (`glm4moe`) and
    /// leaves the rest untouched. `width` is the dimension this instance was
    /// created with; inside the prefix the rotation is NEOX, as in `apply`,
    /// and matches `llama.cpp` for `rope.dimension_count`. When `width` is the
    /// whole head, use `apply`.
    #[cfg(test)] // the blocks rotate at `Positions`: `apply_prefix_at`
    pub(crate) fn apply_prefix(
        &self,
        q: &Tensor,
        k: &Tensor,
        offset: usize,
    ) -> Result<(Tensor, Tensor)> {
        self.apply_prefix_at(q, k, &Positions::Run(offset as u32))
    }

    /// Like `apply_prefix`, with the rows at `positions`.
    pub(crate) fn apply_prefix_at(
        &self,
        q: &Tensor,
        k: &Tensor,
        positions: &Positions,
    ) -> Result<(Tensor, Tensor)> {
        let width = self.inv_freq.dim(1)? * 2;
        let (head_q, head_k) = (q.dim(3)?, k.dim(3)?);
        if width > head_q || width > head_k {
            bail!("RoPE width {width} is wider than the head ({head_q}, {head_k})");
        }
        let (q_rot, k_rot) =
            self.apply_at(&q.narrow(3, 0, width)?, &k.narrow(3, 0, width)?, positions)?;
        Ok((
            Tensor::cat(&[&q_rot, &q.narrow(3, width, head_q - width)?], 3)?,
            Tensor::cat(&[&k_rot, &k.narrow(3, width, head_k - width)?], 3)?,
        ))
    }

    /// Like `apply`, but each value rotates with its neighbor: pairs
    /// `(0, 1), (2, 3)…` (`deepseek2` and `llama`, the way llama.cpp reads
    /// their GGUF).
    pub(crate) fn apply_pairs(
        &self,
        q: &Tensor,
        k: &Tensor,
        offset: usize,
    ) -> Result<(Tensor, Tensor)> {
        let (cos, sin) = self.cos_sin(q, &Positions::Run(offset as u32))?;
        Ok((
            candle_nn::rotary_emb::rope_i(&q.contiguous()?, &cos, &sin)?,
            candle_nn::rotary_emb::rope_i(&k.contiguous()?, &cos, &sin)?,
        ))
    }

    /// Cosines and sines (positions, head_dim / 2) for `q`'s rows at
    /// `positions`, in `q`'s dtype.
    fn cos_sin(&self, q: &Tensor, positions: &Positions) -> Result<(Tensor, Tensor)> {
        let (_, _, len, _) = q.dims4()?;
        // The row whose angles `single` holds or takes: only a run has one.
        let lone = match positions {
            Positions::Run(base) if len == 1 => Some(*base),
            _ => None,
        };
        if let Some(position) = lone {
            let held = self
                .single
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .as_ref()
                .filter(|(at, dtype, _, _)| *at == position && *dtype == q.dtype())
                .map(|(_, _, cos, sin)| (cos.clone(), sin.clone()));
            if let Some(hit) = held {
                return Ok(hit);
            }
        }
        let angles = match positions {
            Positions::Run(base) => Tensor::arange(*base, *base + len as u32, q.device())?
                .to_dtype(DType::F32)?
                .reshape((len, 1))?
                .matmul(&self.inv_freq)?,
            Positions::Grid(grid) => self.grid_angles(grid, len, q.device())?,
        };
        let (cos, sin) = (angles.cos()?, angles.sin()?);
        let (cos, sin) = if self.mscale == 1.0 {
            (cos, sin)
        } else {
            ((cos * self.mscale as f64)?, (sin * self.mscale as f64)?)
        };
        let angles = (cos.to_dtype(q.dtype())?, sin.to_dtype(q.dtype())?);
        if let Some(position) = lone {
            *self.single.lock().unwrap_or_else(PoisonError::into_inner) =
                Some((position, q.dtype(), angles.0.clone(), angles.1.clone()));
        }
        Ok(angles)
    }

    /// Angles (rows, head_dim / 2) of rows with a position per axis: pair `i`
    /// takes h if `i % 3 == 1`, w if `i % 3 == 2`, while that axis has pairs
    /// left, else t (`ggml_mrope_cache_init` of llama.cpp b12835). Its
    /// frequency stays its own.
    fn grid_angles(&self, grid: &[[u32; 3]], len: usize, device: &Device) -> Result<Tensor> {
        let Some([_, h, w]) = self.sections else {
            bail!("this model has no RoPE sections for media positions");
        };
        if grid.len() != len {
            bail!("{} positions for {len} rows", grid.len());
        }
        let pairs = self.inv_freq.dim(1)?;
        let axes: Vec<usize> = (0..pairs)
            .map(|i| match i % 3 {
                1 if i < 3 * h => 1,
                2 if i < 3 * w => 2,
                _ => 0,
            })
            .collect();
        let at: Vec<f32> = grid
            .iter()
            .flat_map(|row| axes.iter().map(|&axis| row[axis] as f32))
            .collect();
        Tensor::from_vec(at, (len, pairs), device)?.broadcast_mul(&self.inv_freq)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_transformers::models::quantized_qwen3::RotaryEmbedding;

    use crate::testing::{bits, rows};

    const GPT_OSS_YARN: Yarn = Yarn {
        factor: 32.0,
        original_context: 4096,
        beta_fast: 32.0,
        beta_slow: 1.0,
    };

    fn random(dims: (usize, usize, usize, usize), seed: u64) -> Tensor {
        rows(dims.0 * dims.1 * dims.2, dims.3, seed)
            .reshape(dims)
            .unwrap()
    }

    #[test]
    fn rope_matches_candles_table_bits() {
        let theirs = RotaryEmbedding::new(DType::F32, 128, 8192, 1e6, &Device::Cpu).unwrap();
        let ours = Rope::new(128, 1e6, &Device::Cpu).unwrap();
        for (offset, seed) in [(0, 1), (1, 2), (5000, 3)] {
            let q = random((1, 4, 7, 128), seed);
            let k = random((1, 2, 7, 128), seed + 10);
            let (oq, ok) = ours.apply(&q, &k, offset).unwrap();
            let (tq, tk) = theirs.apply(&q, &k, offset).unwrap();
            assert_eq!(bits(&oq), bits(&tq), "q at {offset}");
            assert_eq!(bits(&ok), bits(&tk), "k at {offset}");
        }
    }

    #[test]
    fn a_rope_factor_of_1e30_leaves_its_pair_unrotated() {
        let rope = Rope::with_factors(4, 1e6, &[1.0, 1e30], &Device::Cpu).unwrap();
        let x = random((1, 1, 1, 4), 21);
        let got = rope.apply_one(&x, 7).unwrap();
        let (a, b) = (
            got.flatten_all().unwrap().to_vec1::<f32>().unwrap(),
            x.flatten_all().unwrap().to_vec1::<f32>().unwrap(),
        );
        // NEOX pairs are (0, 2) and (1, 3): pair 1 is the one with the huge factor.
        assert_ne!(a[0].to_bits(), b[0].to_bits());
        assert_eq!(a[1].to_bits(), b[1].to_bits());
        assert_eq!(a[3].to_bits(), b[3].to_bits());
    }

    #[test]
    fn rope_with_unit_factors_equals_plain_rope() {
        let plain = Rope::new(8, 1e4, &Device::Cpu).unwrap();
        let unit = Rope::with_factors(8, 1e4, &[1.0; 4], &Device::Cpu).unwrap();
        let (q, k) = (random((1, 2, 5, 8), 31), random((1, 1, 5, 8), 32));
        let (pq, pk) = plain.apply(&q, &k, 3).unwrap();
        let (uq, uk) = unit.apply(&q, &k, 3).unwrap();
        assert_eq!((bits(&pq), bits(&pk)), (bits(&uq), bits(&uk)));
        assert_eq!(bits(&plain.apply_one(&q, 3).unwrap()), bits(&pq));
    }

    #[test]
    fn rope_pairs_rotate_neighboring_values() {
        // Dimension 4: the first pair rotates with position by 1 (θ0 = 1).
        let rope = Rope::new(4, 1e4, &Device::Cpu).unwrap();
        let x = Tensor::new(&[1f32, 0.0, 0.0, 0.0], &Device::Cpu)
            .unwrap()
            .reshape((1, 1, 1, 4))
            .unwrap();
        let (q, k) = rope.apply_pairs(&x, &x, 1).unwrap();
        let want = [1f32.cos(), 1f32.sin(), 0.0, 0.0];
        for t in [q, k] {
            let got = t.flatten_all().unwrap().to_vec1::<f32>().unwrap();
            for (g, w) in got.iter().zip(want) {
                assert!((g - w).abs() < 1e-6, "{got:?} vs {want:?}");
            }
        }
    }

    #[test]
    fn partial_rope_leaves_the_rest_of_the_head_untouched() {
        let prefix = Rope::new(4, 1e4, &Device::Cpu).unwrap();
        let q = random((1, 2, 3, 8), 11);
        let k = random((1, 1, 3, 8), 12);
        let (got_q, got_k) = prefix.apply_prefix(&q, &k, 5).unwrap();
        let (want_q, want_k) = prefix
            .apply(&q.narrow(3, 0, 4).unwrap(), &k.narrow(3, 0, 4).unwrap(), 5)
            .unwrap();
        assert_eq!(bits(&got_q.narrow(3, 0, 4).unwrap()), bits(&want_q));
        assert_eq!(bits(&got_k.narrow(3, 0, 4).unwrap()), bits(&want_k));
        assert_eq!(
            bits(&got_q.narrow(3, 4, 4).unwrap()),
            bits(&q.narrow(3, 4, 4).unwrap())
        );
        assert_eq!(
            bits(&got_k.narrow(3, 4, 4).unwrap()),
            bits(&k.narrow(3, 4, 4).unwrap())
        );
    }

    #[test]
    fn rope_stays_finite_beyond_any_lookup_table() {
        let rope = Rope::new(128, 5e6, &Device::Cpu).unwrap();
        let q = random((1, 4, 3, 128), 7);
        let k = random((1, 2, 3, 128), 8);
        let (q, k) = rope.apply(&q, &k, 300_000).unwrap();
        for t in [q, k] {
            let values = t.flatten_all().unwrap().to_vec1::<f32>().unwrap();
            assert!(values.iter().all(|v| v.is_finite()));
        }
    }

    /// gpt-oss-20b: head 64, base 150000, factor 32, original context 4096, betas 32 and 1.
    /// The correction band is pairs 8 to 18: below it a frequency is untouched,
    /// above it is divided by the factor, inside it the two are mixed.
    #[test]
    fn yarn_scales_the_low_frequencies_only() {
        let yarn = GPT_OSS_YARN;
        let freqs = yarn_inv_freq(64, 150_000.0, yarn);
        let base = |pair: usize| 150_000f32.powf(-(2.0 * pair as f32) / 64.0);
        assert_eq!(freqs[0], 1.0);
        assert_eq!(freqs[8], base(8));
        assert!((freqs[13] - base(13) * 0.515625).abs() <= base(13) * 1e-6);
        assert!((freqs[18] - base(18) / 32.0).abs() <= base(18) * 1e-6);
        assert!((freqs[31] - base(31) / 32.0).abs() <= base(31) * 1e-6);
    }

    /// Cosine and sine carry YaRN's magnitude: 1 + 0.1 ln(32).
    #[test]
    fn yarn_stretches_the_rotated_vector() {
        let yarn = GPT_OSS_YARN;
        let rope = Rope::yarn(64, 150_000.0, yarn, &Device::Cpu).unwrap();
        let q = Tensor::ones((1, 1, 1, 64), DType::F32, &Device::Cpu).unwrap();
        let (rotated, _) = rope.apply(&q, &q, 5).unwrap();
        let norm = rotated
            .sqr()
            .unwrap()
            .sum_all()
            .unwrap()
            .sqrt()
            .unwrap()
            .to_scalar::<f32>()
            .unwrap();
        assert!((norm - 1.3465736 * 8.0).abs() < 1e-4, "{norm}");
    }

    fn sectioned() -> Rope {
        Rope::new(32, 1e7, &Device::Cpu)
            .unwrap()
            .with_sections([6, 5, 5])
            .unwrap()
    }

    /// Text through the grid path is text: the same bits as one position per row.
    #[test]
    fn equal_axes_give_the_bits_of_plain_rope() {
        let plain = Rope::new(32, 1e7, &Device::Cpu).unwrap();
        let (q, k) = (random((1, 4, 7, 64), 1), random((1, 2, 7, 64), 2));
        let grid = Positions::Grid((5000..5007).map(|p| [p; 3]).collect());
        let (wq, wk) = plain.apply_prefix(&q, &k, 5000).unwrap();
        for positions in [Positions::Run(5000), grid] {
            let (gq, gk) = sectioned().apply_prefix_at(&q, &k, &positions).unwrap();
            assert_eq!(
                (bits(&gq), bits(&gk)),
                (bits(&wq), bits(&wk)),
                "{positions:?}"
            );
        }
    }

    /// Pair i turns with h if i % 3 == 1, with w if i % 3 == 2, else with t
    /// (ggml_mrope_cache_init of llama.cpp b12835), at its own frequency; past
    /// three times the pairs of h or of w, with t.
    #[test]
    fn each_pair_turns_with_its_own_axis() {
        let x = Tensor::ones((1, 1, 1, 32), DType::F32, &Device::Cpu).unwrap();
        let at = [3u32, 50, 700];
        for (sections, axes) in [
            ([6, 5, 5], [0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0]),
            ([10, 3, 3], [0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 0, 0, 0, 0, 0, 0]),
        ] {
            let rope = Rope::new(32, 1e7, &Device::Cpu)
                .unwrap()
                .with_sections(sections)
                .unwrap();
            let (got, _) = rope.apply_at(&x, &x, &Positions::Grid(vec![at])).unwrap();
            let got = got.flatten_all().unwrap().to_vec1::<f32>().unwrap();
            for (i, axis) in axes.into_iter().enumerate() {
                let angle = at[axis] as f32 * (1f32 / 1e7f64.powf(2.0 * i as f64 / 32.0) as f32);
                // NEOX: pair i is (i, i + 16), both 1 here.
                assert!(
                    (got[i] - (angle.cos() - angle.sin())).abs() < 1e-4,
                    "{sections:?}, pair {i}"
                );
                assert!(
                    (got[i + 16] - (angle.sin() + angle.cos())).abs() < 1e-4,
                    "{sections:?}, pair {i}"
                );
            }
        }
    }

    #[test]
    fn a_single_row_never_takes_the_angles_of_another_position() {
        let rope = sectioned();
        let x = random((1, 1, 1, 32), 4);
        let run = rope.apply_at(&x, &x, &Positions::Run(290)).unwrap().0;
        let grid = rope
            .apply_at(&x, &x, &Positions::Grid(vec![[290, 3, 4]]))
            .unwrap()
            .0;
        let later = rope.apply_at(&x, &x, &Positions::Run(30)).unwrap().0;
        let again = rope.apply_at(&x, &x, &Positions::Run(290)).unwrap().0;
        assert_ne!(bits(&run), bits(&grid));
        assert_ne!(bits(&run), bits(&later));
        assert_eq!(bits(&run), bits(&again));
    }

    #[test]
    fn a_rope_without_sections_refuses_a_grid() {
        let rope = Rope::new(32, 1e7, &Device::Cpu).unwrap();
        let x = random((1, 1, 1, 32), 4);
        assert!(
            rope.apply_at(&x, &x, &Positions::Grid(vec![[1, 2, 3]]))
                .is_err()
        );
        assert!(rope.with_sections([6, 5, 4]).is_err()); // 15 of 16 pairs
    }
}
