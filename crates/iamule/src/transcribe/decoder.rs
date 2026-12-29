//! Whisper's text decoder with a key/value cache: each step computes the new token
//! only, where candle's recomputes the self-attention of every earlier one. It gives
//! the same output, from the same weights.

use std::collections::HashMap;
use std::sync::Mutex;

use candle_core::{D, DType, Device, Result, Shape, Tensor, bail};
use candle_nn::var_builder::SimpleBackend;
use candle_nn::{Init, LayerNorm, Linear, Module, VarBuilder};
use candle_transformers::models::whisper::{Config, model::Whisper};

/// Loads candle's model for its encoder, and this decoder. Candle's own decoder gets
/// no layers; the few weights it still asks for are shared with this one, not copied.
pub(super) fn load(vb: VarBuilder, config: Config) -> Result<(Whisper, Decoder)> {
    let dtype = vb.dtype();
    let device = vb.device().clone();
    let shared = Shared {
        vb,
        loaded: Mutex::default(),
    };
    let vb = VarBuilder::from_backend(Box::new(shared), dtype, device);
    let decoder = Decoder::load(vb.pp("model.decoder"), &config)?;
    let encoder_only = Config {
        decoder_layers: 0,
        ..config.clone()
    };
    let mut model = Whisper::load(&vb, encoder_only)?;
    model.config = config;
    Ok((model, decoder))
}

/// Hands out the same tensor each time a name is asked for.
struct Shared<'a> {
    vb: VarBuilder<'a>,
    loaded: Mutex<HashMap<String, Tensor>>,
}

impl SimpleBackend for Shared<'_> {
    fn get(&self, s: Shape, name: &str, h: Init, dtype: DType, _device: &Device) -> Result<Tensor> {
        let mut loaded = self.loaded.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(tensor) = loaded.get(name) {
            return Ok(tensor.clone());
        }
        let tensor = self.vb.get_with_hints_dtype(s, name, h, dtype)?;
        loaded.insert(name.to_string(), tensor.clone());
        Ok(tensor)
    }

    fn get_unchecked(&self, name: &str, _dtype: DType, _device: &Device) -> Result<Tensor> {
        bail!("tensor {name} asked for without a shape")
    }

    fn contains_tensor(&self, name: &str) -> bool {
        self.vb.contains_tensor(name)
    }
}

/// The keys (transposed) and values of one attention layer, split in heads and ready
/// to multiply.
type KeyValue = (Tensor, Tensor);

/// What the decoder reads of one window of audio, computed once.
pub(super) struct Audio(Vec<KeyValue>);

/// The self-attention keys and values of the tokens decoded so far; empty at first.
/// Keys are kept not transposed here, so that they grow along the same axis as values.
#[derive(Default)]
pub(super) struct Past(Vec<KeyValue>);

struct Attention {
    query: Linear,
    key: Linear,
    value: Linear,
    out: Linear,
    heads: usize,
    scale: f64,
}

impl Attention {
    fn load(width: usize, heads: usize, vb: VarBuilder) -> Result<Self> {
        Ok(Self {
            query: candle_nn::linear(width, width, vb.pp("q_proj"))?,
            key: candle_nn::linear_no_bias(width, width, vb.pp("k_proj"))?,
            value: candle_nn::linear(width, width, vb.pp("v_proj"))?,
            out: candle_nn::linear(width, width, vb.pp("out_proj"))?,
            heads,
            scale: ((width / heads) as f64).powf(-0.25),
        })
    }

    /// `[1, positions, width]` into `[1, heads, positions, width / heads]`.
    fn split(&self, x: &Tensor) -> Result<Tensor> {
        let (batch, positions, width) = x.dims3()?;
        x.reshape((batch, positions, self.heads, width / self.heads))?
            .transpose(1, 2)?
            .contiguous()
    }

    fn keys_values(&self, x: &Tensor) -> Result<KeyValue> {
        let keys = (self.split(&self.key.forward(x)?)? * self.scale)?;
        Ok((keys, self.split(&self.value.forward(x)?)?))
    }

    /// `keys` come transposed: `[1, heads, width / heads, positions]`.
    fn attend(
        &self,
        x: &Tensor,
        keys: &Tensor,
        values: &Tensor,
        mask: Option<&Tensor>,
    ) -> Result<Tensor> {
        let query = (self.split(&self.query.forward(x)?)? * self.scale)?;
        let mut weights = query.matmul(keys)?;
        if let Some(mask) = mask {
            weights = weights.broadcast_add(mask)?;
        }
        let weights = candle_nn::ops::softmax_last_dim(&weights)?;
        let out = weights.matmul(values)?.transpose(1, 2)?.flatten_from(2)?;
        self.out.forward(&out)
    }
}

struct Block {
    own: Attention,
    own_norm: LayerNorm,
    cross: Attention,
    cross_norm: LayerNorm,
    up: Linear,
    down: Linear,
    norm: LayerNorm,
}

fn layer_norm(width: usize, vb: VarBuilder) -> Result<LayerNorm> {
    let weight = vb.get(width, "weight")?;
    let bias = vb.get(width, "bias")?;
    Ok(LayerNorm::new(weight, bias, 1e-5))
}

impl Block {
    fn load(width: usize, heads: usize, vb: VarBuilder) -> Result<Self> {
        Ok(Self {
            own: Attention::load(width, heads, vb.pp("self_attn"))?,
            own_norm: layer_norm(width, vb.pp("self_attn_layer_norm"))?,
            cross: Attention::load(width, heads, vb.pp("encoder_attn"))?,
            cross_norm: layer_norm(width, vb.pp("encoder_attn_layer_norm"))?,
            up: candle_nn::linear(width, width * 4, vb.pp("fc1"))?,
            down: candle_nn::linear(width * 4, width, vb.pp("fc2"))?,
            norm: layer_norm(width, vb.pp("final_layer_norm"))?,
        })
    }
}

pub(super) struct Decoder {
    tokens: Tensor,
    positions: Tensor,
    blocks: Vec<Block>,
    norm: LayerNorm,
}

impl Decoder {
    fn load(vb: VarBuilder, config: &Config) -> Result<Self> {
        let width = config.d_model;
        let heads = config.decoder_attention_heads;
        Ok(Self {
            tokens: candle_nn::embedding(config.vocab_size, width, vb.pp("embed_tokens"))?
                .embeddings()
                .clone(),
            positions: vb.get(
                (config.max_target_positions, width),
                "embed_positions.weight",
            )?,
            blocks: (0..config.decoder_layers)
                .map(|i| Block::load(width, heads, vb.pp(format!("layers.{i}"))))
                .collect::<Result<_>>()?,
            norm: layer_norm(width, vb.pp("layer_norm"))?,
        })
    }

    /// Prepares the encoder's output for a window.
    pub(super) fn audio(&self, features: &Tensor) -> Result<Audio> {
        let layers = self.blocks.iter().map(|block| {
            let (keys, values) = block.cross.keys_values(features)?;
            Ok((keys.transpose(2, 3)?.contiguous()?, values))
        });
        Ok(Audio(layers.collect::<Result<_>>()?))
    }

    /// The output for `new` tokens, which follow those in `past` and join them.
    pub(super) fn hidden(&self, new: &[u32], audio: &Audio, past: &mut Past) -> Result<Tensor> {
        let before = match past.0.first() {
            Some((keys, _)) => keys.dim(2)?,
            None => 0,
        };
        let count = new.len();
        let total = before + count;
        let device = self.tokens.device();
        let ids = Tensor::new(new, device)?;
        let mut x = self
            .tokens
            .index_select(&ids, 0)?
            .unsqueeze(0)?
            .broadcast_add(&self.positions.narrow(0, before, count)?)?;
        // A new token does not see the ones after it.
        let mask = if count > 1 {
            let mask: Vec<f32> = (0..count)
                .flat_map(|i| {
                    (0..total).map(move |j| {
                        if j > before + i {
                            f32::NEG_INFINITY
                        } else {
                            0.0
                        }
                    })
                })
                .collect();
            Some(Tensor::from_vec(mask, (count, total), device)?)
        } else {
            None
        };
        for (i, (block, (cross_keys, cross_values))) in self.blocks.iter().zip(&audio.0).enumerate()
        {
            let y = block.own_norm.forward(&x)?;
            let (mut keys, mut values) = block.own.keys_values(&y)?;
            if let Some((old_keys, old_values)) = past.0.get(i) {
                keys = Tensor::cat(&[old_keys, &keys], 2)?;
                values = Tensor::cat(&[old_values, &values], 2)?;
            }
            let transposed = keys.transpose(2, 3)?.contiguous()?;
            x = (&x + block.own.attend(&y, &transposed, &values, mask.as_ref())?)?;
            if i < past.0.len() {
                past.0[i] = (keys, values);
            } else {
                past.0.push((keys, values));
            }
            let y = block.cross_norm.forward(&x)?;
            x = (&x + block.cross.attend(&y, cross_keys, cross_values, None)?)?;
            let y = block.up.forward(&block.norm.forward(&x)?)?.gelu()?;
            x = (&x + block.down.forward(&y)?)?;
        }
        self.norm.forward(&x)
    }

    /// The logits after the token at `position` of `hidden`.
    pub(super) fn logits(&self, hidden: &Tensor, position: usize) -> Result<Vec<f32>> {
        let last = hidden.narrow(D::Minus2, position, 1)?;
        last.matmul(&self.tokens.unsqueeze(0)?.t()?)?
            .flatten_all()?
            .to_vec1()
    }
}

#[cfg(test)]
mod tests {
    use candle_core::IndexOp;
    use candle_nn::VarMap;

    use super::*;

    #[test]
    fn gives_what_candle_gives_recomputing_everything() {
        let config = Config {
            num_mel_bins: 4,
            max_source_positions: 6,
            d_model: 8,
            encoder_attention_heads: 2,
            encoder_layers: 1,
            vocab_size: 40,
            max_target_positions: 16,
            decoder_attention_heads: 2,
            decoder_layers: 2,
            suppress_tokens: Vec::new(),
        };
        let device = Device::Cpu;
        let map = VarMap::new();
        let vb = VarBuilder::from_varmap(&map, DType::F32, &device);
        let mut candle = Whisper::load(&vb, config.clone()).unwrap();
        let (_, decoder) = load(vb, config).unwrap();
        for var in map.all_vars() {
            let random = Tensor::randn(0f32, 0.5, var.shape(), &device).unwrap();
            var.set(&random).unwrap();
        }
        let close = |a: Vec<f32>, b: Vec<f32>| {
            assert_eq!(a.len(), b.len());
            for (a, b) in a.iter().zip(&b) {
                assert!((a - b).abs() <= 1e-4 * (1.0 + b.abs()), "{a} != {b}");
            }
        };
        // Two windows: nothing of the first may reach the second.
        for _ in 0..2 {
            let features = Tensor::randn(0f32, 1.0, (1, 6, 8), &device).unwrap();
            let audio = decoder.audio(&features).unwrap();
            let mut past = Past::default();
            let tokens: [u32; 8] = [1, 2, 3, 4, 5, 6, 7, 8];
            let mut done = 0;
            // The prompt at once, then token by token.
            for end in 3..=tokens.len() {
                let all = Tensor::new(&tokens[..end], &device)
                    .unwrap()
                    .unsqueeze(0)
                    .unwrap();
                let whole = candle.decoder.forward(&all, &features, done == 0).unwrap();
                let hidden = decoder
                    .hidden(&tokens[done..end], &audio, &mut past)
                    .unwrap();
                let positions: Vec<usize> = (done..end).collect();
                for position in positions {
                    let last = whole.i((.., position..position + 1, ..)).unwrap();
                    let expected = candle.decoder.final_linear(&last).unwrap();
                    close(
                        decoder.logits(&hidden, position - done).unwrap(),
                        expected.flatten_all().unwrap().to_vec1().unwrap(),
                    );
                }
                done = end;
            }
        }
    }
}
