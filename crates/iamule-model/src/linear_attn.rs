//! Linear attention of Qwen3.5 (`qwen35moe`): a gated delta net. Instead of
//! the keys and values of every position, a block keeps a fixed state: the
//! last inputs its causal convolution needs and, per value head, a matrix the
//! delta rule updates one position at a time. Computing it is what
//! `llama.cpp` calls `build_layer_attn_linear`. KDA, the linear attention of
//! `glm5-next` (see `kda`), shares the delta rule, the convolution and the
//! handling of the state with it.

use anyhow::{Context, Result, ensure};
use candle_core::{D, DType, Device, Tensor};

use crate::inkling::rms_plain;
use crate::kv::{LayerState, MAX_MARKS, Marks, Recurrent};
use crate::source::TensorSource;
use crate::stage::{Linear, LinearDims, ModelConfig, OutputGate, dequantized_shaped};

/// Two projections of the same input: two tensors, or (`qwen4exp`) one fused
/// tensor whose output is the first one's rows followed by the second's.
#[derive(Clone)]
enum Projections {
    Separate(Linear, Linear),
    Fused { both: Linear, first: usize },
}

impl Projections {
    /// `blk.N.{fused}.weight` when the GGUF has it, else `{first}` and `{second}`.
    /// `first_width` is the output width of the first projection.
    fn load(
        source: &mut dyn TensorSource,
        p: &str,
        (first, second): (&str, &str),
        fused: &str,
        first_width: usize,
    ) -> Result<Self> {
        match Linear::load(source, &format!("{p}.{fused}.weight")) {
            Ok(both) => Ok(Self::Fused {
                both,
                first: first_width,
            }),
            Err(fused_err) => {
                let mut load = |name: &str| {
                    Linear::load(source, &format!("{p}.{name}.weight")).with_context(|| {
                        format!("neither {p}.{fused}.weight ({fused_err}) nor {p}.{name}.weight")
                    })
                };
                Ok(Self::Separate(load(first)?, load(second)?))
            }
        }
    }

    fn forward(&self, x: &Tensor) -> Result<(Tensor, Tensor)> {
        match self {
            Self::Separate(a, b) => Ok((a.forward(x)?, b.forward(x)?)),
            Self::Fused { both, first } => {
                let out = both.forward(x)?;
                let rest = out.dim(D::Minus1)? - first;
                Ok((
                    out.narrow(D::Minus1, 0, *first)?.contiguous()?,
                    out.narrow(D::Minus1, *first, rest)?.contiguous()?,
                ))
            }
        }
    }
}

#[derive(Clone)]
pub(crate) struct LinearAttention {
    /// x → q, k and v side by side (before the convolution), and the gate `z`
    /// of the output norm.
    qkv_gate: Projections,
    /// x → one `beta` logit per value head, and one `alpha` logit per value head.
    beta_alpha: Projections,
    /// What the output norm is gated by: `z` through this function.
    gate_fn: OutputGate,
    /// (channels, kernel): one filter per channel.
    conv: Tensor,
    /// Bias of `alpha`, per value head.
    dt_bias: Tensor,
    /// Per value head, already negative (`-exp(A_log)`).
    a: Tensor,
    /// Weight of the norm of the output of each head.
    norm: Tensor,
    out: Linear,
    dims: LinearDims,
    eps: f32,
}

impl LinearAttention {
    /// The attention of block `layer`, whose tensors are `blk.{layer}.attn_qkv`,
    /// `blk.{layer}.attn_gate` and `blk.{layer}.ssm_*`.
    pub(crate) fn load(
        source: &mut dyn TensorSource,
        cfg: &ModelConfig,
        layer: usize,
    ) -> Result<Self> {
        let dims = cfg
            .linear
            .ok_or_else(|| anyhow::anyhow!("the model has no linear attention"))?;
        let p = format!("blk.{layer}");
        let vector = |source: &mut dyn TensorSource, name: &str, len: usize| {
            dequantized_shaped(source, &format!("{p}.{name}"), &[len])
        };
        let qkv_gate = Projections::load(
            source,
            &p,
            ("attn_qkv", "attn_gate"),
            "attn_qkv_gate",
            dims.conv_channels(),
        )?;
        let beta_alpha = Projections::load(
            source,
            &p,
            ("ssm_beta", "ssm_alpha"),
            "ssm_beta_alpha",
            dims.v_heads,
        )?;
        let conv = dequantized_shaped(
            source,
            &format!("{p}.ssm_conv1d.weight"),
            &[dims.conv_channels(), dims.conv_kernel],
        )?;
        let dt_bias = vector(source, "ssm_dt.bias", dims.v_heads)?;
        let a = vector(source, "ssm_a", dims.v_heads)?;
        let norm = vector(source, "ssm_norm.weight", dims.value_width)?;
        let out = Linear::load(source, &format!("{p}.ssm_out.weight"))?;
        Ok(Self {
            qkv_gate,
            beta_alpha,
            gate_fn: cfg.linear_gate,
            conv,
            dt_bias,
            a,
            norm,
            out,
            dims,
            eps: cfg.rms_norm_eps(),
        })
    }

    /// `x` (1, l, hidden) at `offset` → (1, l, hidden). `cache` is this
    /// layer's entry in the conversation's `KvCache`: its state must have
    /// folded in exactly `offset` positions.
    pub(crate) fn forward(
        &self,
        x: &Tensor,
        offset: usize,
        cache: &mut Option<LayerState>,
    ) -> Result<Tensor> {
        let held = self.state_at(cache, offset, x.device())?;
        self.forward_in(x, offset, held)
    }

    /// [`Self::forward`] on a state already at `offset` (from `state_at`), for a
    /// block that touched the state before the attention.
    pub(crate) fn forward_in(
        &self,
        x: &Tensor,
        offset: usize,
        held: &mut Recurrent,
    ) -> Result<Tensor> {
        let (b, l, _) = x.dims3()?;
        ensure!(b == 1, "linear attention runs one conversation at a time");
        let LinearDims {
            state: width,
            value_width: vw,
            k_heads,
            v_heads,
            ..
        } = self.dims;

        let (qkv, z) = self.qkv_gate.forward(x)?;
        let (beta, alpha) = self.beta_alpha.forward(x)?;
        let z = z.to_dtype(DType::F32)?;
        let beta = candle_nn::ops::sigmoid(&beta.to_dtype(DType::F32)?)?;
        let alpha = alpha.to_dtype(DType::F32)?;
        // g < 0: how much of the state a position keeps is exp(g).
        let g = softplus(&alpha.broadcast_add(&self.dt_bias)?)?.broadcast_mul(&self.a)?;

        // What this call starts from: the state before it, kept as marks when
        // the call is short enough to roll back inside it.
        let keep = l <= MAX_MARKS;
        let qkv = qkv.to_dtype(DType::F32)?;
        let (mixed, conv) = causal_conv(&qkv, &self.conv, &held.conv)?;
        let keys = k_heads * width;
        let q = mixed.narrow(D::Minus1, 0, keys)?;
        let k = mixed.narrow(D::Minus1, keys, keys)?;
        let v = mixed.narrow(D::Minus1, 2 * keys, v_heads * vw)?;
        let spread = |t: Tensor| spread_heads(&t, l, &self.dims, self.eps);
        let q = (spread(q)? / (width as f64).sqrt())?;
        let k = spread(k)?;
        let v = v.contiguous()?.reshape((l, v_heads, vw))?;

        // The state changes only when the whole call has succeeded.
        let mut delta = held.delta.clone();
        let (heads, deltas) = delta_rule(
            &mut delta,
            &q,
            &k,
            &v,
            &g.squeeze(0)?,
            Beta::Same(&beta.squeeze(0)?),
            keep,
        )?;
        commit_state(held, offset, delta, deltas, conv, &qkv)?;

        // RMS norm of each head, gated by silu(z) (sigmoid(z) in Qwen4).
        let heads = candle_nn::ops::rms_norm(&heads.contiguous()?, &self.norm, self.eps)?;
        let z = z.reshape((l, v_heads, vw))?;
        let gate = match self.gate_fn {
            OutputGate::Silu => candle_nn::ops::silu(&z)?,
            OutputGate::Sigmoid => candle_nn::ops::sigmoid(&z)?,
        };
        let gated = (heads * gate)?;
        self.out.forward(&gated.reshape((1, l, v_heads * vw))?)
    }

    /// This layer's state in `cache`, rolled back to `offset` positions (or
    /// created empty): what a call at `offset` starts from.
    pub(crate) fn state_at<'a>(
        &self,
        cache: &'a mut Option<LayerState>,
        offset: usize,
        device: &Device,
    ) -> Result<&'a mut Recurrent> {
        crate::kv::recurrent_at(cache, offset, || empty_state(&self.dims, device))
    }
}

/// A fresh state of one linear block.
fn empty_state(dims: &LinearDims, device: &Device) -> Result<Recurrent> {
    Ok(Recurrent {
        conv: Tensor::zeros(
            (dims.conv_kernel - 1, dims.conv_channels()),
            DType::F32,
            device,
        )?,
        delta: Tensor::zeros(
            (dims.v_heads, dims.state, dims.value_width),
            DType::F32,
            device,
        )?,
        len: 0,
        marks: None,
        ple: None,
    })
}

/// L2-norms the `rows` rows of q or k, then repeats the key heads to the value
/// heads. The GGUF lists the value heads so that head `h` reads the q and k
/// head `h % k_heads`: the heads of q and k repeat as a whole.
fn spread_heads(t: &Tensor, rows: usize, dims: &LinearDims, eps: f32) -> Result<Tensor> {
    let t = t.contiguous()?.reshape((rows, dims.k_heads, dims.state))?;
    let t = l2_norm(&t, eps as f64)?;
    let copies = vec![&t; dims.v_heads / dims.k_heads];
    Ok(Tensor::cat(&copies, 1)?)
}

/// The epsilon `nemochonk.cpp` normalizes q and k with, whatever the model's
/// RMS epsilon is.
const GDP_L2_EPS: f32 = 1e-6;

#[derive(Clone)]
pub(crate) struct GatedDeltaProduct {
    q: Linear,
    k: Linear,
    v: Linear,
    gate: Linear,
    beta: Linear,
    alpha: Linear,
    conv: Tensor,
    dt_bias: Tensor,
    a: Tensor,
    norm: Tensor,
    out: Linear,
    dims: LinearDims,
    eps: f32,
    decay_min: f32,
}

impl GatedDeltaProduct {
    pub(crate) fn load(
        source: &mut dyn TensorSource,
        cfg: &ModelConfig,
        layer: usize,
    ) -> Result<Self> {
        let dims = cfg
            .linear
            .ok_or_else(|| anyhow::anyhow!("the model has no linear attention"))?;
        let p = format!("blk.{layer}");
        let vector = |source: &mut dyn TensorSource, name: &str, len: usize| {
            dequantized_shaped(source, &format!("{p}.{name}"), &[len])
        };
        let q = Linear::load(source, &format!("{p}.attn_q.weight"))?;
        let k = Linear::load(source, &format!("{p}.attn_k.weight"))?;
        let v = Linear::load(source, &format!("{p}.attn_v.weight"))?;
        let gate = Linear::load(source, &format!("{p}.attn_gate.weight"))?;
        let beta = Linear::load(source, &format!("{p}.ssm_beta.weight"))?;
        let alpha = Linear::load(source, &format!("{p}.ssm_alpha.weight"))?;
        let conv = dequantized_shaped(
            source,
            &format!("{p}.ssm_conv1d.weight"),
            &[dims.conv_channels(), dims.conv_kernel],
        )?;
        let dt_bias = vector(source, "ssm_dt.bias", dims.v_heads)?;
        let a = vector(source, "ssm_a.weight", dims.v_heads)?;
        let norm = vector(source, "ssm_norm.weight", dims.inner)?;
        let out = Linear::load(source, &format!("{p}.attn_output.weight"))?;
        Ok(Self {
            q,
            k,
            v,
            gate,
            beta,
            alpha,
            conv,
            dt_bias,
            a,
            norm,
            out,
            dims,
            eps: cfg.rms_norm_eps(),
            decay_min: cfg.linear_decay_min,
        })
    }

    pub(crate) fn forward(
        &self,
        x: &Tensor,
        offset: usize,
        cache: &mut Option<LayerState>,
    ) -> Result<Tensor> {
        let (b, l, _) = x.dims3()?;
        ensure!(b == 1, "linear attention runs one conversation at a time");
        let held = crate::kv::recurrent_at(cache, offset, || empty_state(&self.dims, x.device()))?;
        let LinearDims {
            state: d,
            value_width: dv,
            householder: r,
            k_heads: h,
            v_heads: hv,
            inner,
            ..
        } = self.dims;

        let q = self.q.forward(x)?; // (1,l,h*d)
        let k = self.k.forward(x)?; // (1,l,r*h*d)
        let v = self.v.forward(x)?; // (1,l,r*hv*dv)
        let z = self.gate.forward(x)?.to_dtype(DType::F32)?;
        let beta = candle_nn::ops::sigmoid(&self.beta.forward(x)?.to_dtype(DType::F32)?)?;
        let alpha = self.alpha.forward(x)?.to_dtype(DType::F32)?;
        // decay only on step 0: clamp(softplus(alpha+dt_bias)*a, decay_min, 0)
        let mut g = softplus(&alpha.broadcast_add(&self.dt_bias)?)?.broadcast_mul(&self.a)?;
        g = g.minimum(0f64)?;
        if self.decay_min.is_finite() {
            g = g.maximum(self.decay_min)?;
        }

        let keep = l <= MAX_MARKS;
        let qkv = Tensor::cat(&[&q, &k, &v], 2)?.to_dtype(DType::F32)?;
        let (mixed, conv) = causal_conv(&qkv, &self.conv, &held.conv)?;
        let qn = h * d;
        let kn = r * h * d;
        let q = mixed.narrow(D::Minus1, 0, qn)?;
        let k = mixed.narrow(D::Minus1, qn, kn)?;
        let v = mixed.narrow(D::Minus1, qn + kn, r * inner)?.contiguous()?;

        // q is also scaled by 1/sqrt(d), as ggml_gated_delta_net_ext does (by
        // 1/sqrt(S_v), with v padded to d in nemochonk.cpp).
        let q = (spread_heads(&q, l, &self.dims, GDP_L2_EPS)? / (d as f64).sqrt())?;
        let k = spread_heads(&k, l * r, &self.dims, GDP_L2_EPS)?.reshape((l, r, hv, d))?;

        let v = v.reshape((l, r, hv, dv))?;
        let beta = beta.reshape((l, r, hv))?;
        let g = g.squeeze(0)?; // (l,hv)

        let mut delta = held.delta.clone();
        let (heads, deltas) = delta_rule_gdp(&mut delta, &q, &k, &v, &g, &beta, r, keep)?;
        commit_state(held, offset, delta, deltas, conv, &qkv)?;

        // Match nemochonk.cpp: rms_norm(out * silu(z), eps) * ssm_norm,
        // with rms_norm computed per head over `value_width` and `ssm_norm` shaped [inner].
        let z = z.reshape((l, hv, dv))?;
        let gated = (heads.contiguous()? * candle_nn::ops::silu(&z)?)?;
        let normed = rms_plain(&gated, self.eps as f64)?;
        let scaled = normed.reshape((l, inner))?.broadcast_mul(&self.norm)?;
        self.out.forward(&scaled.reshape((1, l, inner))?)
    }
}

/// Folds a call of `l = inputs.dim(1)` positions from `offset` into `held`: the
/// new `delta` and `conv`, and the marks to roll back inside the call when the
/// delta rule kept them (`deltas` is empty for a call longer than `MAX_MARKS`,
/// which also drops any marks the previous call had kept, now stale).
/// `inputs` (1, l, channels) are the convolution's inputs. `pre_conv` is the
/// conv before this call, still in `held.conv` until the last line.
pub(crate) fn commit_state(
    held: &mut Recurrent,
    offset: usize,
    delta: Tensor,
    deltas: Vec<Tensor>,
    conv: Tensor,
    inputs: &Tensor,
) -> Result<()> {
    held.delta = delta;
    held.len = offset + inputs.dim(1)?;
    held.marks = if deltas.is_empty() {
        None
    } else {
        Some(Marks {
            deltas,
            pre_conv: held.conv.clone(),
            inputs: inputs.squeeze(0)?.contiguous()?,
        })
    };
    held.conv = conv;
    Ok(())
}

/// The causal convolution of `inputs` (1, l, channels) over the positions, then
/// silu (`kv::causal_conv` plus the activation): `held` is (kernel - 1,
/// channels), `weights` (channels, kernel). Returns the convolved rows
/// (l, channels) and the new state, which the caller keeps only once the whole
/// call has succeeded.
pub(crate) fn causal_conv(
    inputs: &Tensor,
    weights: &Tensor,
    held: &Tensor,
) -> Result<(Tensor, Tensor)> {
    let (sum, conv) = crate::kv::causal_conv(held, &inputs.squeeze(0)?, weights, weights.dim(1)?)?;
    Ok((candle_nn::ops::silu(&sum)?, conv))
}

/// `ln(1 + e^x)`, without overflowing for a large `x`.
pub(crate) fn softplus(x: &Tensor) -> Result<Tensor> {
    let small = (x.exp()? + 1.0)?.log()?;
    let large = x.gt(20f64)?;
    Ok(large.where_cond(x, &small)?)
}

/// `x / sqrt(sum(x²) + eps)` over the last dimension.
pub(crate) fn l2_norm(x: &Tensor, eps: f64) -> Result<Tensor> {
    let norm = (x.sqr()?.sum_keepdim(D::Minus1)? + eps)?.sqrt()?;
    Ok(x.broadcast_div(&norm)?)
}

/// The gate of the delta rule, (l, heads).
#[derive(Clone, Copy)]
pub(crate) enum Beta<'a> {
    /// The state erases and writes with the same gate.
    Same(&'a Tensor),
    /// RDA: it erases with `erase` and writes with `write`.
    Split {
        erase: &'a Tensor,
        write: &'a Tensor,
    },
}

/// GDP: `updates` Householder steps per token; decay only on step 0 and read
/// after step `updates - 1`. State is (heads, key_dim, value_dim), so
/// value_dim < key_dim gives a rectangular state directly.
/// q: (l, heads, key_dim), k: (l, updates, heads, key_dim), v: (l, updates, heads, value_dim),
/// g: (l, heads) decay applied on step 0 only, beta: (l, updates, heads).
#[allow(clippy::too_many_arguments)]
pub(crate) fn delta_rule_gdp(
    state: &mut Tensor,
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    g: &Tensor,
    beta: &Tensor,
    updates: usize,
    keep_marks: bool,
) -> Result<(Tensor, Vec<Tensor>)> {
    let l = q.dim(0)?;
    let mut answers = Vec::with_capacity(l);
    let mut deltas = Vec::new();
    if keep_marks {
        deltas.reserve(l + 1);
        deltas.push(state.clone());
    }
    let keep = g.exp()?.reshape((l, g.dim(1)?, 1, 1))?;
    for t in 0..l {
        let qt = q.get(t)?; // (heads, key_dim)
        // (updates, heads, key_dim), (updates, heads, value_dim), (updates, heads)
        let (k, v, beta) = (k.get(t)?, v.get(t)?, beta.get(t)?);
        *state = state.broadcast_mul(&keep.get(t)?)?;
        for step in 0..updates {
            let (k, v, beta) = (k.get(step)?, v.get(step)?, beta.get(step)?);
            *state = write_step(state.clone(), &k, &v, Beta::Same(&beta))?;
        }
        if keep_marks {
            deltas.push(state.clone());
        }
        // read after last step
        answers.push(qt.unsqueeze(1)?.matmul(state)?.squeeze(1)?);
    }
    Ok((Tensor::stack(&answers, 0)?, deltas))
}

/// One write of the delta rule on an already decayed `state` (heads, key,
/// value): the state learns what its own reading `S^T k` got wrong. `k` and `v`
/// are (heads, width) and the gates (heads).
fn write_step(state: Tensor, k: &Tensor, v: &Tensor, beta: Beta) -> Result<Tensor> {
    let gate = |x: &Tensor| x.unsqueeze(1);
    // What the state predicts for k, per head: (heads, value).
    let guess = k.unsqueeze(1)?.matmul(&state)?.squeeze(1)?;
    let delta = match beta {
        Beta::Same(beta) => (v - guess)?.broadcast_mul(&gate(beta)?)?,
        // Written as two products: `sigmoid(write)` stays finite where a ratio
        // of the two gates would not.
        Beta::Split { erase, write } => {
            (v.broadcast_mul(&gate(write)?)? - guess.broadcast_mul(&gate(erase)?)?)?
        }
    }
    .unsqueeze(1)?;
    Ok((state + k.unsqueeze(2)?.matmul(&delta)?)?)
}

/// The delta rule, one position after another, on `state` (heads, key, value):
/// the state decays by `exp(g)`, learns what its own reading `S^T k` got wrong
/// by `beta`, and answers `S^T q`. `q`, `k`, `v` are (l, heads, width); `g`
/// (l, heads), or (l, heads, width) when each component of the key decays on its
/// own (KDA), and `beta` (l, heads). Returns the answers, (l, heads, width), and the `delta`
/// before the call followed by its state after each position (`l + 1` entries,
/// in call order) — kept as marks so the layer can roll back inside the call.
/// When `keep_marks` is false no copies are kept, so a call longer than
/// `MAX_MARKS` does not retain `l` tensors it would then throw away.
pub(crate) fn delta_rule(
    state: &mut Tensor,
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    g: &Tensor,
    beta: Beta,
    keep_marks: bool,
) -> Result<(Tensor, Vec<Tensor>)> {
    let l = q.dim(0)?;
    let mut answers = Vec::with_capacity(l);
    let mut deltas = Vec::new();
    if keep_marks {
        deltas.reserve(l + 1);
        deltas.push(state.clone());
    }
    for t in 0..l {
        let row = |x: &Tensor| -> Result<Tensor> { Ok(x.narrow(0, t, 1)?.squeeze(0)?) };
        let (q, k, v) = (row(q)?, row(k)?, row(v)?);
        let keep = row(g)?.exp()?;
        let keep = if g.rank() == 2 {
            keep.reshape((g.dim(1)?, 1, 1))?
        } else {
            keep.unsqueeze(2)?
        };
        let decayed = state.broadcast_mul(&keep)?;
        *state = match beta {
            Beta::Same(beta) => write_step(decayed, &k, &v, Beta::Same(&row(beta)?))?,
            Beta::Split { erase, write } => {
                let (erase, write) = (&row(erase)?, &row(write)?);
                write_step(decayed, &k, &v, Beta::Split { erase, write })?
            }
        };
        if keep_marks {
            deltas.push(state.clone());
        }
        answers.push(q.unsqueeze(1)?.matmul(state)?.squeeze(1)?);
    }
    Ok((Tensor::stack(&answers, 0)?, deltas))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kv::BEYOND_LAST_CALL;
    use crate::source::GgufFile;
    use crate::testing::{
        TINY_HIDDEN, TempFile, bits, rows, tiny_qwen35_dense_gguf, tiny_qwen35_gguf,
    };

    fn tiny(device: &Device) -> (LinearAttention, ModelConfig) {
        tiny_gguf(&tiny_qwen35_gguf(), device)
    }

    fn tiny_gguf(gguf: &[u8], device: &Device) -> (LinearAttention, ModelConfig) {
        static FILES: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let n = FILES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let file = TempFile::new(&format!("linear-attn-{n}"), gguf);
        let mut source = GgufFile::open(&file.0).unwrap();
        let cfg = ModelConfig::from_metadata(source.metadata()).unwrap();
        let mut source = crate::source::OnDevice {
            inner: &mut source,
            device,
        };
        let attn = LinearAttention::load(&mut source, &cfg, 0).unwrap();
        (attn, cfg)
    }

    fn input(n: usize, seed: u64) -> Tensor {
        rows(n, TINY_HIDDEN, seed).unsqueeze(0).unwrap()
    }

    fn column(t: &Tensor) -> Vec<Vec<f32>> {
        t.squeeze(0).unwrap().to_vec2().unwrap()
    }

    /// What the block gives for `x`, position after position, in plain scalar
    /// loops from its own projections: the convolution, the norms, the delta
    /// rule and the gated output norm, written as the model defines them.
    fn by_hand(attn: &LinearAttention, x: &Tensor) -> Vec<Vec<f32>> {
        let d = attn.dims;
        let (w, vh, kh) = (d.state, d.v_heads, d.k_heads);
        let channels = d.conv_channels();
        let l = x.dim(1).unwrap();
        let (qkv, z) = attn.qkv_gate.forward(x).unwrap();
        let (beta, alpha) = attn.beta_alpha.forward(x).unwrap();
        let (qkv, z, beta, alpha) = (column(&qkv), column(&z), column(&beta), column(&alpha));
        let filters: Vec<Vec<f32>> = attn.conv.to_vec2().unwrap();
        let dt: Vec<f32> = attn.dt_bias.to_vec1().unwrap();
        let a: Vec<f32> = attn.a.to_vec1().unwrap();
        let norm: Vec<f32> = attn.norm.to_vec1().unwrap();
        let silu = |v: f32| v / (1.0 + (-v).exp());
        let sigmoid = |v: f32| 1.0 / (1.0 + (-v).exp());
        let gate = |v: f32| match attn.gate_fn {
            OutputGate::Silu => silu(v),
            OutputGate::Sigmoid => sigmoid(v),
        };

        // The convolution input of position t - (kernel - 1) + j, zero before 0.
        let conv: Vec<Vec<f32>> = (0..l)
            .map(|t| {
                (0..channels)
                    .map(|c| {
                        let sum: f32 = (0..d.conv_kernel)
                            .map(|j| {
                                let at = t as isize - (d.conv_kernel - 1 - j) as isize;
                                if at < 0 {
                                    0.0
                                } else {
                                    filters[c][j] * qkv[at as usize][c]
                                }
                            })
                            .sum();
                        silu(sum)
                    })
                    .collect()
            })
            .collect();

        let mut state = vec![vec![vec![0f32; w]; w]; vh];
        let mut out = Vec::new();
        for t in 0..l {
            let unit = |from: usize| -> Vec<f32> {
                let v = &conv[t][from..from + w];
                let n = (v.iter().map(|x| x * x).sum::<f32>() + 1e-6).sqrt();
                v.iter().map(|x| x / n).collect()
            };
            let mut heads = vec![0f32; vh * w];
            for h in 0..vh {
                let q: Vec<f32> = unit((h % kh) * w)
                    .iter()
                    .map(|x| x / (w as f32).sqrt())
                    .collect();
                let k = unit(kh * w + (h % kh) * w);
                let v = &conv[t][2 * kh * w + h * w..2 * kh * w + (h + 1) * w];
                let x = alpha[t][h] + dt[h];
                let g = (1.0 + x.exp()).ln() * a[h];
                let b = sigmoid(beta[t][h]);
                for row in state[h].iter_mut() {
                    for s in row.iter_mut() {
                        *s *= g.exp();
                    }
                }
                let guess: Vec<f32> = (0..w)
                    .map(|j| (0..w).map(|i| state[h][i][j] * k[i]).sum())
                    .collect();
                for i in 0..w {
                    for j in 0..w {
                        state[h][i][j] += k[i] * (v[j] - guess[j]) * b;
                    }
                }
                let answer: Vec<f32> = (0..w)
                    .map(|j| (0..w).map(|i| state[h][i][j] * q[i]).sum())
                    .collect();
                let rms = (answer.iter().map(|x| x * x).sum::<f32>() / w as f32 + 1e-6).sqrt();
                for j in 0..w {
                    heads[h * w + j] = answer[j] / rms * norm[j] * gate(z[t][h * w + j]);
                }
            }
            out.push(heads);
        }
        // The output projection is the one thing not redone by hand.
        let heads = Tensor::new(out.concat(), &Device::Cpu)
            .unwrap()
            .reshape((1, l, vh * w))
            .unwrap();
        column(&attn.out.forward(&heads).unwrap())
    }

    /// The forward of `attn` on `x` matches the hand-computed steps, channel
    /// by channel.
    fn assert_matches_by_hand(attn: &LinearAttention, x: &Tensor) {
        let want = by_hand(attn, x);
        let got = column(&attn.forward(x, 0, &mut None).unwrap());
        assert_eq!(got.len(), want.len());
        for (t, (got, want)) in got.iter().zip(&want).enumerate() {
            for (c, (g, w)) in got.iter().zip(want).enumerate() {
                assert!(
                    (g - w).abs() <= 1e-4 * (1.0 + w.abs()),
                    "position {t}, channel {c}: {g} against {w}"
                );
            }
        }
    }

    #[test]
    fn merged_qkv_gate_and_beta_alpha_compute_as_the_separate_tensors() {
        // Same weights, stored separate and merged: bit-identical outputs.
        let (separate, _) = tiny_gguf(&tiny_qwen35_gguf(), &Device::Cpu);
        let (merged, _) = tiny_gguf(&crate::testing::tiny_qwen35_gguf_merged(), &Device::Cpu);
        assert!(matches!(merged.qkv_gate, Projections::Fused { .. }));
        assert!(matches!(merged.beta_alpha, Projections::Fused { .. }));
        let x = input(5, 7);
        assert_eq!(
            bits(&separate.forward(&x, 0, &mut None).unwrap()),
            bits(&merged.forward(&x, 0, &mut None).unwrap())
        );
    }

    #[test]
    fn a_sigmoid_gated_linear_block_matches_a_hand_computed_step() {
        let (mut attn, _) = tiny(&Device::Cpu);
        attn.gate_fn = OutputGate::Sigmoid;
        assert_matches_by_hand(&attn, &input(5, 3));
        // And it is not the SiLU gate.
        let (silu, _) = tiny(&Device::Cpu);
        let x = input(5, 3);
        assert_ne!(
            bits(&attn.forward(&x, 0, &mut None).unwrap()),
            bits(&silu.forward(&x, 0, &mut None).unwrap())
        );
    }

    #[test]
    fn a_linear_block_without_its_projections_names_both_spellings() {
        let gguf = crate::testing::tiny_qwen35_gguf_without("attn_qkv");
        let file = TempFile::new("linear-attn-missing", &gguf);
        let mut source = GgufFile::open(&file.0).unwrap();
        let cfg = ModelConfig::from_metadata(source.metadata()).unwrap();
        let err = LinearAttention::load(&mut source, &cfg, 0)
            .err()
            .unwrap()
            .to_string();
        assert!(
            err.contains("attn_qkv_gate") && err.contains("attn_qkv.weight"),
            "{err}"
        );
    }

    #[test]
    fn a_linear_block_matches_a_hand_computed_step() {
        let (attn, _) = tiny(&Device::Cpu);
        assert_matches_by_hand(&attn, &input(5, 3));
    }

    #[test]
    fn n1_delta_rule_is_bit_identical_to_gdn() {
        // n=1, square state: GDP step matches the existing delta rule.
        let mut s1 = Tensor::zeros((2usize, 4usize, 4usize), DType::F32, &Device::Cpu).unwrap();
        let mut s2 = s1.clone();
        let q = Tensor::randn(0f32, 1f32, (3usize, 2usize, 4usize), &Device::Cpu).unwrap();
        let k = Tensor::randn(0f32, 1f32, (3usize, 2usize, 4usize), &Device::Cpu).unwrap();
        let v = Tensor::randn(0f32, 1f32, (3usize, 2usize, 4usize), &Device::Cpu).unwrap();
        let g = Tensor::from_vec(
            vec![-0.1f32, -0.2, -0.05, -0.3, -0.1, -0.4],
            (3usize, 2usize),
            &Device::Cpu,
        )
        .unwrap();
        let b = Tensor::from_vec(
            vec![0.2f32, 0.8, 0.4, 0.6, 0.9, 0.1],
            (3usize, 2usize),
            &Device::Cpu,
        )
        .unwrap();
        let (y1, m1) = delta_rule(&mut s1, &q, &k, &v, &g, Beta::Same(&b), true).unwrap();
        let k2 = k.reshape((3usize, 1usize, 2usize, 4usize)).unwrap();
        let v2 = v.reshape((3usize, 1usize, 2usize, 4usize)).unwrap();
        let b2 = b.reshape((3usize, 1usize, 2usize)).unwrap();
        let (y2, m2) = delta_rule_gdp(&mut s2, &q, &k2, &v2, &g, &b2, 1, true).unwrap();
        assert_eq!(bits(&y1), bits(&y2));
        assert_eq!(bits(&s1), bits(&s2));
        assert_eq!(m1.len(), m2.len());
        for (a, c) in m1.iter().zip(&m2) {
            assert_eq!(bits(a), bits(c));
        }
    }

    /// The pinned scalar case: inputs, and the references for `n1` and `n3`
    /// Householder steps.
    fn gdp_reference() -> serde_json::Value {
        serde_json::from_str(include_str!("../../iamule/manifests/gdp-reference.json")).unwrap()
    }

    fn floats(value: &serde_json::Value) -> Vec<f32> {
        let values = value.as_array().unwrap().iter();
        values.map(|v| v.as_f64().unwrap() as f32).collect()
    }

    /// The pinned inputs cut to `updates` steps (q, k, v, g, beta), and a zero state.
    fn scalar_case(updates: usize) -> (Tensor, Tensor, Tensor, Tensor, Tensor, Tensor) {
        let inputs = &gdp_reference()["inputs"];
        let size = |name: &str| inputs[name].as_u64().unwrap() as usize;
        let (heads, d, dv) = (size("heads"), size("key_dim"), size("value_dim"));
        let tokens = size("tokens");
        // The JSON pins three steps per token.
        let tensor = |name: &str, shape: &[usize]| {
            Tensor::from_vec(floats(&inputs[name]), shape, &Device::Cpu).unwrap()
        };
        let cut = |t: Tensor| t.narrow(1, 0, updates).unwrap();
        (
            tensor("q", &[tokens, heads, d]),
            cut(tensor("k", &[tokens, 3, heads, d])),
            cut(tensor("v", &[tokens, 3, heads, dv])),
            tensor("g", &[tokens, heads]),
            cut(tensor("beta", &[tokens, 3, heads])),
            Tensor::zeros((heads, d, dv), DType::F32, &Device::Cpu).unwrap(),
        )
    }

    #[test]
    fn delta_rule_matches_scalar_reference_for_one_and_three_steps() {
        for steps in [1, 3] {
            let (q, k, v, g, beta, mut state) = scalar_case(steps);
            let (y, marks) =
                delta_rule_gdp(&mut state, &q, &k, &v, &g, &beta, steps, true).unwrap();
            let case = &gdp_reference()[format!("n{steps}")];
            let (want_y, want_state) = (floats(&case["outputs"]), floats(&case["final_state"]));
            let got_y: Vec<Vec<Vec<f32>>> = y.to_vec3().unwrap();
            for (t, want) in want_y.iter().enumerate() {
                assert!(
                    (got_y[t][0][0] - want).abs() < 1e-5,
                    "{} vs {want}",
                    got_y[t][0][0]
                );
            }
            let got_state: Vec<f32> = state.flatten_all().unwrap().to_vec1().unwrap();
            for (got, want) in got_state.iter().zip(&want_state) {
                assert!((got - want).abs() < 1e-5, "{got} vs {want}");
            }
            assert_eq!(marks.len(), 3); // pre + 2 tokens
        }
    }

    #[test]
    fn rectangular_matches_zero_padded_square() {
        // value_dim < key_dim should equal a square state whose extra value cols are zero.
        let mut s_rect = Tensor::zeros((1usize, 4usize, 2usize), DType::F32, &Device::Cpu).unwrap();
        let mut s_sq = Tensor::zeros((1usize, 4usize, 4usize), DType::F32, &Device::Cpu).unwrap();
        let q = Tensor::randn(0f32, 1f32, (3usize, 1usize, 4usize), &Device::Cpu).unwrap();
        let k = Tensor::randn(0f32, 1f32, (3usize, 2usize, 1usize, 4usize), &Device::Cpu).unwrap();
        let v_small =
            Tensor::randn(0f32, 1f32, (3usize, 2usize, 1usize, 2usize), &Device::Cpu).unwrap();
        let pad =
            Tensor::zeros((3usize, 2usize, 1usize, 2usize), DType::F32, &Device::Cpu).unwrap();
        let v_big = Tensor::cat(&[&v_small, &pad], 3).unwrap();
        let g =
            Tensor::from_vec(vec![-0.1f32, -0.2, -0.05], (3usize, 1usize), &Device::Cpu).unwrap();
        let beta = Tensor::from_vec(
            vec![0.3f32, 0.7, 0.2, 0.9, 0.5, 0.4],
            (3usize, 2usize, 1usize),
            &Device::Cpu,
        )
        .unwrap();
        let (y_rect, _) =
            delta_rule_gdp(&mut s_rect, &q, &k, &v_small, &g, &beta, 2, false).unwrap();
        let (y_sq, _) = delta_rule_gdp(&mut s_sq, &q, &k, &v_big, &g, &beta, 2, false).unwrap();
        let y_sq_narrow = y_sq.narrow(2, 0, 2).unwrap();
        let a: Vec<f32> = y_rect.flatten_all().unwrap().to_vec1().unwrap();
        let b: Vec<f32> = y_sq_narrow.flatten_all().unwrap().to_vec1().unwrap();
        for (i, (x, y)) in a.iter().zip(&b).enumerate() {
            assert!((x - y).abs() < 1e-4, "idx {i}: {x} vs {y}");
        }
        // state: first 2 value cols match, rest zero
        let sr: Vec<f32> = s_rect.flatten_all().unwrap().to_vec1().unwrap();
        let ss: Vec<Vec<Vec<f32>>> = s_sq.to_vec3().unwrap();
        for row in 0..4 {
            assert!((sr[row * 2] - ss[0][row][0]).abs() < 1e-4);
            assert!((sr[row * 2 + 1] - ss[0][row][1]).abs() < 1e-4);
            assert!(ss[0][row][2].abs() < 1e-5);
            assert!(ss[0][row][3].abs() < 1e-5);
        }
    }

    #[test]
    fn gdp_chunk_equals_one_token_at_a_time() {
        let mut s_whole =
            Tensor::zeros((2usize, 4usize, 4usize), DType::F32, &Device::Cpu).unwrap();
        let mut s_step = s_whole.clone();
        let q = Tensor::randn(0f32, 1f32, (5usize, 2usize, 4usize), &Device::Cpu).unwrap();
        let k = Tensor::randn(0f32, 1f32, (5usize, 3usize, 2usize, 4usize), &Device::Cpu).unwrap();
        let v = Tensor::randn(0f32, 1f32, (5usize, 3usize, 2usize, 4usize), &Device::Cpu).unwrap();
        let g = Tensor::randn(0f32, 0.2f32, (5usize, 2usize), &Device::Cpu)
            .unwrap()
            .neg()
            .unwrap();
        let beta = candle_nn::ops::sigmoid(
            &Tensor::randn(0f32, 1f32, (5usize, 3usize, 2usize), &Device::Cpu).unwrap(),
        )
        .unwrap();
        let (y_whole, _) = delta_rule_gdp(&mut s_whole, &q, &k, &v, &g, &beta, 3, false).unwrap();
        let mut ys = Vec::new();
        for t in 0..5 {
            let qt = q.narrow(0, t, 1).unwrap();
            let kt = k.narrow(0, t, 1).unwrap();
            let vt = v.narrow(0, t, 1).unwrap();
            let gt = g.narrow(0, t, 1).unwrap();
            let bt = beta.narrow(0, t, 1).unwrap();
            let (y, _) = delta_rule_gdp(&mut s_step, &qt, &kt, &vt, &gt, &bt, 3, false).unwrap();
            ys.push(y);
        }
        let y_steps = Tensor::cat(&ys, 0).unwrap();
        assert_eq!(bits(&y_whole), bits(&y_steps));
        assert_eq!(bits(&s_whole), bits(&s_step));
    }

    #[test]
    fn gdp_rolls_back_bit_identical_to_recompute() {
        // simulate marks like commit_state does: pre + after each token
        let mut state = Tensor::zeros((1usize, 2usize, 2usize), DType::F32, &Device::Cpu).unwrap();
        let q = Tensor::randn(0f32, 1f32, (4usize, 1usize, 2usize), &Device::Cpu).unwrap();
        let k = Tensor::randn(0f32, 1f32, (4usize, 2usize, 1usize, 2usize), &Device::Cpu).unwrap();
        let v = Tensor::randn(0f32, 1f32, (4usize, 2usize, 1usize, 2usize), &Device::Cpu).unwrap();
        let g = Tensor::from_vec(
            vec![-0.1f32, -0.2, -0.05, -0.3],
            (4usize, 1usize),
            &Device::Cpu,
        )
        .unwrap();
        let beta = Tensor::from_vec(
            vec![0.2f32, 0.8, 0.4, 0.6, 0.9, 0.1, 0.3, 0.7],
            (4usize, 2usize, 1usize),
            &Device::Cpu,
        )
        .unwrap();
        let (_y, marks) = delta_rule_gdp(&mut state, &q, &k, &v, &g, &beta, 2, true).unwrap();
        assert_eq!(marks.len(), 5);
        // rollback to 2 tokens means use marks[2]
        let mut rolled = marks[2].clone();
        let q2 = q.narrow(0, 2, 2).unwrap();
        let k2 = k.narrow(0, 2, 2).unwrap();
        let v2 = v.narrow(0, 2, 2).unwrap();
        let g2 = g.narrow(0, 2, 2).unwrap();
        let b2 = beta.narrow(0, 2, 2).unwrap();
        let (y_rolled, _) = delta_rule_gdp(&mut rolled, &q2, &k2, &v2, &g2, &b2, 2, false).unwrap();
        // recompute from scratch
        let mut fresh = Tensor::zeros((1usize, 2usize, 2usize), DType::F32, &Device::Cpu).unwrap();
        let (y_fresh, _) = delta_rule_gdp(&mut fresh, &q, &k, &v, &g, &beta, 2, false).unwrap();
        let y_fresh_tail = y_fresh.narrow(0, 2, 2).unwrap();
        assert_eq!(bits(&y_rolled), bits(&y_fresh_tail));
        assert_eq!(bits(&rolled), bits(&fresh));
    }

    fn tiny_gdp(
        device: &Device,
        r: usize,
        key: usize,
        value: usize,
    ) -> (GatedDeltaProduct, ModelConfig) {
        let gguf = crate::testing::tiny_gdp_gguf_with(2, r, key, value);
        static FILES: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(100);
        let n = FILES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let file = TempFile::new(&format!("gdp-{n}"), &gguf);
        let mut source = GgufFile::open(&file.0).unwrap();
        let cfg = ModelConfig::from_metadata(source.metadata()).unwrap();
        let mut source = crate::source::OnDevice {
            inner: &mut source,
            device,
        };
        let attn = GatedDeltaProduct::load(&mut source, &cfg, 0).unwrap();
        (attn, cfg)
    }

    /// Plain scalar f32 reference for a `GatedDeltaProduct` block, matching
    /// llama.cpp's `nemochonk.cpp` (b13743): causal conv + silu, L2-norm q
    /// (scaled by `1/sqrt(d)` as in `ggml_gated_delta_net_ext` with `v` padded
    /// to `d`) and k, `g = clamp(softplus(alpha + dt_bias) * a, decay_min, 0)`,
    /// decay on step 0 only, read after step `r - 1`,
    /// `rms_norm(out * silu(z), eps) * ssm_norm` with `ssm_norm` shaped `[inner]`,
    /// and output projection `attn_output.weight`.
    fn by_hand_gdp(attn: &GatedDeltaProduct, x: &Tensor) -> Vec<Vec<f32>> {
        let dims = attn.dims;
        let (d, dv, r, kh, vh) = (
            dims.state,
            dims.value_width,
            dims.householder,
            dims.k_heads,
            dims.v_heads,
        );
        let channels = dims.conv_channels();
        let l = x.dim(1).unwrap();
        let q = column(&attn.q.forward(x).unwrap());
        let k = column(&attn.k.forward(x).unwrap());
        let v = column(&attn.v.forward(x).unwrap());
        let z = column(&attn.gate.forward(x).unwrap());
        let beta = column(&attn.beta.forward(x).unwrap());
        let alpha = column(&attn.alpha.forward(x).unwrap());
        let qkv: Vec<Vec<f32>> = (0..l)
            .map(|t| {
                let mut row = Vec::with_capacity(channels);
                row.extend_from_slice(&q[t]);
                row.extend_from_slice(&k[t]);
                row.extend_from_slice(&v[t]);
                row
            })
            .collect();
        let filters: Vec<Vec<f32>> = attn.conv.to_vec2().unwrap();
        let dt: Vec<f32> = attn.dt_bias.to_vec1().unwrap();
        let a: Vec<f32> = attn.a.to_vec1().unwrap();
        let norm: Vec<f32> = attn.norm.to_vec1().unwrap();
        let silu = |val: f32| val / (1.0 + (-val).exp());
        let sigmoid = |val: f32| 1.0 / (1.0 + (-val).exp());
        let softplus_f32 = |val: f32| {
            if val > 20.0 {
                val
            } else {
                (1.0 + val.exp()).ln()
            }
        };

        let conv: Vec<Vec<f32>> = (0..l)
            .map(|t| {
                (0..channels)
                    .map(|c| {
                        let sum: f32 = (0..dims.conv_kernel)
                            .map(|j| {
                                let at = t as isize - (dims.conv_kernel - 1 - j) as isize;
                                if at < 0 {
                                    0.0
                                } else {
                                    filters[c][j] * qkv[at as usize][c]
                                }
                            })
                            .sum();
                        silu(sum)
                    })
                    .collect()
            })
            .collect();

        let unit = |slice: &[f32]| -> Vec<f32> {
            let n = (slice.iter().map(|val| val * val).sum::<f32>() + GDP_L2_EPS).sqrt();
            slice.iter().map(|val| val / n).collect()
        };
        let qn = kh * d;
        let kn = r * kh * d;
        let mut state = vec![vec![vec![0f32; dv]; d]; vh];
        let mut out = Vec::with_capacity(l);
        for t in 0..l {
            let mut heads = vec![0f32; vh * dv];
            for h in 0..vh {
                let kh_i = h % kh;
                let qt: Vec<f32> = unit(&conv[t][kh_i * d..(kh_i + 1) * d])
                    .into_iter()
                    .map(|val| val / (d as f32).sqrt())
                    .collect();
                let raw_g = softplus_f32(alpha[t][h] + dt[h]) * a[h];
                let g = raw_g.min(0.0).max(attn.decay_min);
                for step in 0..r {
                    let k_off = qn + step * kh * d + kh_i * d;
                    let kt = unit(&conv[t][k_off..k_off + d]);
                    let v_off = qn + kn + step * vh * dv + h * dv;
                    let vt = &conv[t][v_off..v_off + dv];
                    let bt = sigmoid(beta[t][step * vh + h]);
                    if step == 0 {
                        let keep = g.exp();
                        for row in state[h].iter_mut() {
                            for s in row.iter_mut() {
                                *s *= keep;
                            }
                        }
                    }
                    let guess: Vec<f32> = (0..dv)
                        .map(|j| (0..d).map(|i| state[h][i][j] * kt[i]).sum())
                        .collect();
                    for i in 0..d {
                        for j in 0..dv {
                            state[h][i][j] += kt[i] * (vt[j] - guess[j]) * bt;
                        }
                    }
                }
                let answer: Vec<f32> = (0..dv)
                    .map(|j| (0..d).map(|i| state[h][i][j] * qt[i]).sum())
                    .collect();
                let gated: Vec<f32> = (0..dv)
                    .map(|j| answer[j] * silu(z[t][h * dv + j]))
                    .collect();
                let rms =
                    (gated.iter().map(|val| val * val).sum::<f32>() / dv as f32 + attn.eps).sqrt();
                for j in 0..dv {
                    heads[h * dv + j] = gated[j] / rms * norm[h * dv + j];
                }
            }
            out.push(heads);
        }
        let heads = Tensor::new(out.concat(), &Device::Cpu)
            .unwrap()
            .reshape((1, l, vh * dv))
            .unwrap();
        column(&attn.out.forward(&heads).unwrap())
    }

    fn assert_gdp_matches_by_hand(attn: &GatedDeltaProduct, x: &Tensor) {
        let want = by_hand_gdp(attn, x);
        let got = column(&attn.forward(x, 0, &mut None).unwrap());
        crate::testing::assert_close(&got, &want);
    }

    #[test]
    fn gdp_block_matches_by_hand() {
        let x = rows(5, 16, 7).unsqueeze(0).unwrap();
        // Square n=3.
        let (sq, cfg) = tiny_gdp(&Device::Cpu, 3, 4, 4);
        assert_eq!(cfg.linear.unwrap().householder, 3);
        assert_gdp_matches_by_hand(&sq, &x);
        // Rectangular n=3 (value_width < key_dim).
        let (rect, _) = tiny_gdp(&Device::Cpu, 3, 4, 2);
        assert_gdp_matches_by_hand(&rect, &x);
        // Single Householder step n=1 with finite decay_min clamp.
        let (mut single, _) = tiny_gdp(&Device::Cpu, 1, 4, 4);
        single.decay_min = -0.05;
        assert_gdp_matches_by_hand(&single, &x);
    }

    #[test]
    fn gdp_applies_decay_only_on_first_update() {
        // Non-zero initial state and strong decay (-2.0): decaying once yields
        // exp(-2.0) * s0, whereas decaying on every update would yield exp(-4.0) * s0.
        let s0 = Tensor::from_vec(
            vec![2.0f32, -3.0, 1.5, 4.0],
            (1usize, 2usize, 2usize),
            &Device::Cpu,
        )
        .unwrap();
        let q =
            Tensor::from_vec(vec![1.0f32, 0.0], (1usize, 1usize, 2usize), &Device::Cpu).unwrap();
        let k = Tensor::zeros((1usize, 2usize, 1usize, 2usize), DType::F32, &Device::Cpu).unwrap();
        let v = Tensor::zeros((1usize, 2usize, 1usize, 2usize), DType::F32, &Device::Cpu).unwrap();
        let g = Tensor::from_vec(vec![-2.0f32], (1usize, 1usize), &Device::Cpu).unwrap();
        let beta = Tensor::zeros((1usize, 2usize, 1usize), DType::F32, &Device::Cpu).unwrap();
        let mut state = s0.clone();
        let (y, _) = delta_rule_gdp(&mut state, &q, &k, &v, &g, &beta, 2, false).unwrap();
        let once = (-2.0f32).exp();
        let got_state: Vec<f32> = state.flatten_all().unwrap().to_vec1().unwrap();
        let want_state: Vec<f32> = s0
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap()
            .into_iter()
            .map(|val| val * once)
            .collect();
        for (i, (got, want)) in got_state.iter().zip(&want_state).enumerate() {
            assert!((got - want).abs() < 1e-6, "state[{i}]: {got} vs {want}");
        }
        let got_y: Vec<f32> = y.flatten_all().unwrap().to_vec1().unwrap();
        assert!((got_y[0] - 2.0 * once).abs() < 1e-6);
        assert!((got_y[1] - -3.0 * once).abs() < 1e-6);
    }

    #[test]
    fn gdp_block_rolls_back_bit_identical_to_recompute() {
        let (attn, _) = tiny_gdp(&Device::Cpu, 3, 4, 2);
        let x = rows(5, 16, 9).unsqueeze(0).unwrap();
        let state = |cache: &Option<LayerState>| -> (Vec<u32>, Vec<u32>, usize) {
            match cache.as_ref() {
                Some(LayerState::Recurrent(r)) => (bits(&r.conv), bits(&r.delta), r.len),
                _ => panic!("expected recurrent GDP state"),
            }
        };
        // Chunk equals token-by-token.
        let whole = attn.forward(&x, 0, &mut None).unwrap();
        let mut step_cache = None;
        let steps: Vec<Tensor> = (0..5)
            .map(|t| {
                attn.forward(&x.narrow(1, t, 1).unwrap(), t, &mut step_cache)
                    .unwrap()
            })
            .collect();
        assert_eq!(bits(&whole), bits(&Tensor::cat(&steps, 1).unwrap()));

        // Roll back n positions inside the marks window.
        for n in 1..=4usize {
            let keep = 5 - n;
            let mut cache = None;
            attn.forward(&x, 0, &mut cache).unwrap();
            let len = crate::kv::cached_len(&cache);
            crate::kv::truncate_layer(&mut cache, len - n).unwrap();
            let (back_conv, back_delta, back_len) = state(&cache);
            let back_out = attn
                .forward(&x.narrow(1, keep, 1).unwrap(), keep, &mut cache)
                .unwrap();

            let mut fresh = None;
            attn.forward(&x.narrow(1, 0, keep).unwrap(), 0, &mut fresh)
                .unwrap();
            let (fresh_conv, fresh_delta, fresh_len) = state(&fresh);
            let fresh_out = attn
                .forward(&x.narrow(1, keep, 1).unwrap(), keep, &mut fresh)
                .unwrap();
            assert_eq!(back_conv, fresh_conv, "n={n} conv");
            assert_eq!(back_delta, fresh_delta, "n={n} delta");
            assert_eq!(back_len, fresh_len, "n={n} len");
            assert_eq!(bits(&back_out), bits(&fresh_out), "n={n} out");
        }
    }

    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "needs a CUDA device"]
    fn gdp_gpu_matches_cpu() {
        let (cpu, _) = tiny_gdp(&Device::Cpu, 3, 4, 4);
        let device = crate::testing::gpu();
        let (gpu, _) = tiny_gdp(&device, 3, 4, 4);
        let x = rows(4, 16, 5).unsqueeze(0).unwrap();
        let y_cpu = cpu.forward(&x, 0, &mut None).unwrap();
        let y_gpu = gpu
            .forward(&x.to_device(&device).unwrap(), 0, &mut None)
            .unwrap();
        let a: Vec<f32> = y_cpu.flatten_all().unwrap().to_vec1().unwrap();
        let b: Vec<f32> = y_gpu
            .to_device(&Device::Cpu)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1()
            .unwrap();
        for (i, (x, y)) in a.iter().zip(&b).enumerate() {
            assert!((x - y).abs() < 1e-3, "idx {i}: {x} vs {y}");
        }
    }

    /// The dense Qwen3.8 shape: three value heads for each key head. The
    /// forward matches the hand-computed steps, where value head `h` reads
    /// the q and k of head `h % k_heads`.
    #[test]
    fn three_v_heads_per_k_head_reuse_q_and_k_by_h_mod_k() {
        let (attn, cfg) = tiny_gguf(&tiny_qwen35_dense_gguf(), &Device::Cpu);
        let linear = cfg.linear.unwrap();
        assert_eq!(linear.v_heads, 3 * linear.k_heads);
        assert_matches_by_hand(&attn, &input(5, 3));
    }

    /// The wide Qwen3.5-122B shape: four value heads for each key head. The
    /// forward matches the hand-computed steps, where value head `h` reads
    /// the q and k of head `h % k_heads`.
    #[test]
    fn four_v_heads_per_k_head_reuse_q_and_k_by_h_mod_k() {
        let (attn, cfg) = tiny_gguf(&crate::testing::tiny_qwen35_wide_gguf(), &Device::Cpu);
        let linear = cfg.linear.unwrap();
        assert_eq!(linear.v_heads, 4 * linear.k_heads);
        assert_matches_by_hand(&attn, &input(5, 3));
    }

    #[test]
    fn linear_attention_is_the_same_one_token_at_a_time_or_in_a_chunk() {
        let (attn, _) = tiny(&Device::Cpu);
        let x = input(7, 5);
        let whole = attn.forward(&x, 0, &mut None).unwrap();

        let mut cache = None;
        let steps: Vec<Tensor> = (0..7)
            .map(|t| {
                attn.forward(&x.narrow(1, t, 1).unwrap(), t, &mut cache)
                    .unwrap()
            })
            .collect();
        assert_eq!(bits(&whole), bits(&Tensor::cat(&steps, 1).unwrap()));
        assert_eq!(crate::kv::cached_len(&cache), 7);

        // Two chunks, the second on the state the first left.
        let mut cache = None;
        let first = attn
            .forward(&x.narrow(1, 0, 3).unwrap(), 0, &mut cache)
            .unwrap();
        let second = attn
            .forward(&x.narrow(1, 3, 4).unwrap(), 3, &mut cache)
            .unwrap();
        assert_eq!(
            bits(&whole),
            bits(&Tensor::cat(&[first, second], 1).unwrap())
        );
    }

    #[test]
    fn a_linear_block_rolls_back_only_within_its_marks() {
        let (attn, _) = tiny(&Device::Cpu);
        let x = input(4, 9);
        let mut cache = None;
        attn.forward(&x, 0, &mut cache).unwrap();
        // Inside the marks window (the last call of 4): rollback to 2 is fine.
        attn.forward(&x.narrow(1, 2, 1).unwrap(), 2, &mut cache)
            .unwrap();
        assert_eq!(crate::kv::cached_len(&cache), 3);
        // A second call longer than `MAX_MARKS` keeps no marks: rollback fails.
        let long = input(crate::kv::MAX_MARKS + 5, 13);
        attn.forward(&long, 3, &mut cache).unwrap();
        let len = crate::kv::cached_len(&cache);
        let err = crate::kv::truncate_layer(&mut cache, len - 1)
            .unwrap_err()
            .to_string();
        assert!(err.contains(BEYOND_LAST_CALL), "{err}");
        // From 0 it starts again.
        attn.forward(&x, 0, &mut cache).unwrap();
        assert_eq!(crate::kv::cached_len(&cache), 4);
    }

    /// Rolling back N positions of the last call gives the same bits as
    /// processing only the first `l - N` positions, both for the state
    /// (`conv` and `delta`) and for the next output.
    #[test]
    fn rolls_back_n_positions_bit_identical_to_recompute() {
        let (attn, _) = tiny(&Device::Cpu);
        let x = input(5, 7);
        // (conv, delta, len) of a cache's linear state.
        let state = |cache: &Option<LayerState>| -> (Vec<u32>, Vec<u32>, usize) {
            match cache.as_ref() {
                Some(LayerState::Recurrent(r)) => (bits(&r.conv), bits(&r.delta), r.len),
                _ => panic!("a linear layer kept its state"),
            }
        };
        for n in 1..=4usize {
            let keep = 5 - n;
            let mut cache = None;
            attn.forward(&x, 0, &mut cache).unwrap();
            let len = crate::kv::cached_len(&cache);
            crate::kv::truncate_layer(&mut cache, len - n).unwrap();
            let (back_conv, back_delta, back_len) = state(&cache);
            let back_out = attn
                .forward(&x.narrow(1, keep, 1).unwrap(), keep, &mut cache)
                .unwrap();

            let mut fresh = None;
            let _short = attn
                .forward(&x.narrow(1, 0, keep).unwrap(), 0, &mut fresh)
                .unwrap();
            let (fresh_conv, fresh_delta, fresh_len) = state(&fresh);
            let fresh_out = attn
                .forward(&x.narrow(1, keep, 1).unwrap(), keep, &mut fresh)
                .unwrap();
            assert_eq!(back_conv, fresh_conv, "n={n} conv");
            assert_eq!(back_delta, fresh_delta, "n={n} delta");
            assert_eq!(back_len, fresh_len, "n={n} len");
            assert_eq!(bits(&back_out), bits(&fresh_out), "n={n} out");
        }
    }

    /// `truncate` refuses an offset outside the marks window: the state of a
    /// position before the last call started cannot be restored, since the
    /// marks remember only the last call.
    #[test]
    fn truncate_beyond_marks_fails() {
        let (attn, _) = tiny(&Device::Cpu);
        let x = input(5, 7);
        let mut cache = None;
        // First call of 3 positions: marks cover offsets 0..=3.
        attn.forward(&x.narrow(1, 0, 3).unwrap(), 0, &mut cache)
            .unwrap();
        // Second call of 2 positions from offset 3: marks now cover 3..=5.
        attn.forward(&x.narrow(1, 3, 2).unwrap(), 3, &mut cache)
            .unwrap();
        // Going back into the first call (offset 2) is beyond the last call's marks.
        let err = crate::kv::truncate_layer(&mut cache, 2)
            .unwrap_err()
            .to_string();
        assert!(err.contains(BEYOND_LAST_CALL), "{err}");
    }

    /// A call longer than `MAX_MARKS` keeps no marks: rolling back inside it
    /// fails as before, since keeping a mark per position would not fit the
    /// budget the plan sets.
    #[test]
    fn long_prompt_keeps_no_marks() {
        let (attn, _) = tiny(&Device::Cpu);
        let x = input(crate::kv::MAX_MARKS + 5, 11);
        let mut cache = None;
        attn.forward(&x, 0, &mut cache).unwrap();
        let len = crate::kv::cached_len(&cache);
        let err = crate::kv::truncate_layer(&mut cache, len - 1)
            .unwrap_err()
            .to_string();
        assert!(err.contains(BEYOND_LAST_CALL), "{err}");
    }

    /// The path of a `qwen35moe` fixture (the four-block cut of Qwen3.6 by
    /// default, overridable through `IAMULE_TEST_MODEL`).
    fn qwen35_path() -> std::path::PathBuf {
        std::env::var_os("IAMULE_TEST_MODEL").map_or_else(
            || {
                std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                    .join("../../models/Qwen3.6-35B-A3B-first4.gguf")
            },
            std::path::PathBuf::from,
        )
    }

    /// `n` random input rows (1, n, hidden) for the model whose config is `cfg`,
    /// seeded by `seed`. The real model's hidden size is read from the GGUF.
    fn real_input(cfg: &ModelConfig, n: usize, seed: u64) -> Tensor {
        let h = cfg.hidden_size;
        crate::testing::rows(n, h, seed).unsqueeze(0).unwrap()
    }

    /// Measures the cost of the two rollback options on the real `qwen35moe`
    /// fixture, so the choice the plan makes (marks vs. recomputation) is backed
    /// by real numbers. `marks` is the cost of `truncate` after a call of five
    /// positions (it restores the saved deltas and rebuilds `conv`); `recompute`
    /// is the cost of running the four positions again from the saved state
    /// before the call. Marks must cost less, since a clone per position is
    /// cheaper than a trunk pass per position.
    #[test]
    #[ignore = "needs the Qwen3.6 first4 fixture in IAMULE_TEST_MODEL"]
    fn marks_vs_checkpoint_choice() {
        use std::time::Instant;

        let path = qwen35_path();
        if !path.exists() {
            eprintln!("{} is not here, skipped", path.display());
            return;
        }
        let mut source = GgufFile::open(&path).unwrap();
        let cfg = ModelConfig::from_metadata(source.metadata()).unwrap();
        let mut on_device = crate::source::OnDevice {
            inner: &mut source,
            device: &Device::Cpu,
        };
        let attn = LinearAttention::load(&mut on_device, &cfg, 0).unwrap();
        let x = real_input(&cfg, 5, 7);
        // Warm up: run forward once so the weights and buffers are paged in.
        attn.forward(&x, 0, &mut None).unwrap();

        // Marks: forward 5 positions (keeps marks since 5 <= MAX_MARKS), then
        // truncate back to 1. Measure the truncate cost.
        let mut marks_cache = None;
        attn.forward(&x, 0, &mut marks_cache).unwrap();
        let start = Instant::now();
        crate::kv::truncate_layer(&mut marks_cache, 1).unwrap();
        let marks_ms = start.elapsed().as_secs_f64() * 1000.0;

        // Recompute: forward 5 positions from a fresh state, then forward the
        // four positions 1..=4 again from the saved pre-call state (a fresh
        // cache of 1 position has the same delta as the one marks would
        // restore to). Measure the cost of recomputing those four positions.
        let mut recompute_cache = None;
        attn.forward(&x.narrow(1, 0, 1).unwrap(), 0, &mut recompute_cache)
            .unwrap();
        let recompute_input = x.narrow(1, 1, 4).unwrap();
        let start = Instant::now();
        attn.forward(&recompute_input, 1, &mut recompute_cache)
            .unwrap();
        let recompute_ms = start.elapsed().as_secs_f64() * 1000.0;

        println!(
            "marks_vs_checkpoint_choice (Qwen3.6 first4): marks truncate = {marks_ms:.3} ms, \
             recompute 4 positions = {recompute_ms:.3} ms"
        );
        assert!(
            marks_ms < recompute_ms,
            "marks cost {marks_ms:.3} ms must be cheaper than recomputation {recompute_ms:.3} ms"
        );
    }

    /// The same block on the GPU gives its answer within the tolerance of the
    /// CPU.
    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "needs a CUDA device"]
    fn a_linear_block_on_the_gpu_computes_as_on_the_cpu() {
        use crate::testing::{GPU_PART_TOLERANCE, relative_gap};
        let gpu = crate::testing::gpu();
        let (on_cpu, _) = tiny(&Device::Cpu);
        let (on_gpu, _) = tiny(&gpu);
        let x = input(6, 11);
        let want = on_cpu.forward(&x, 0, &mut None).unwrap();
        let got = on_gpu
            .forward(&x.to_device(&gpu).unwrap(), 0, &mut None)
            .unwrap();
        assert!(got.device().is_cuda(), "computed off the GPU");
        let gap = relative_gap(&want, &got);
        assert!(gap < GPU_PART_TOLERANCE, "{gap}");
    }
}
