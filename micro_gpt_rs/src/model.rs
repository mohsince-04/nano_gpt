use crate::ops::{gelu, layer_norm, matmul_2d, softmax_rows};
use crate::weights::WeightsBin;

pub struct BlockWeights {
    pub ln1_w: Vec<f32>,
    pub ln1_b: Vec<f32>,
    pub qkv_w: Vec<f32>,
    pub proj_w: Vec<f32>,
    pub ln2_w: Vec<f32>,
    pub ln2_b: Vec<f32>,
    pub mlp_fc1_w: Vec<f32>,
    pub mlp_fc1_b: Vec<f32>,
    pub mlp_fc2_w: Vec<f32>,
    pub mlp_fc2_b: Vec<f32>,
}

pub struct TinyGPTModel {
    pub vocab_size: usize,
    pub block_size: usize,
    pub embed_dim: usize,
    pub num_heads: usize,
    pub tok_emb: Vec<f32>,
    pub pos_emb: Vec<f32>,
    pub blocks: Vec<BlockWeights>,
    pub ln_f_w: Vec<f32>,
    pub ln_f_b: Vec<f32>,
    pub head_w: Vec<f32>,
}

impl TinyGPTModel {
    pub fn from_weights(w: &WeightsBin) -> Result<Self, String> {
        let vocab_size = w.header.vocab_size as usize;
        let block_size = w.header.block_size as usize;
        let embed_dim = w.header.embed_dim as usize;
        let num_heads = w.header.num_heads as usize;
        let num_layers = w.header.num_layers as usize;

        let mut blocks = Vec::with_capacity(num_layers);
        for l in 0..num_layers {
            let p = format!("blocks.{l}");
            blocks.push(BlockWeights {
                ln1_w: w.tensor_f32_checked(&format!("{p}.ln1.weight"), &[embed_dim])?,
                ln1_b: w.tensor_f32_checked(&format!("{p}.ln1.bias"), &[embed_dim])?,
                qkv_w: w.tensor_f32_checked(&format!("{p}.attn.qkv.weight"), &[3 * embed_dim, embed_dim])?,
                proj_w: w.tensor_f32_checked(&format!("{p}.attn.proj.weight"), &[embed_dim, embed_dim])?,
                ln2_w: w.tensor_f32_checked(&format!("{p}.ln2.weight"), &[embed_dim])?,
                ln2_b: w.tensor_f32_checked(&format!("{p}.ln2.bias"), &[embed_dim])?,
                mlp_fc1_w: w.tensor_f32_checked(&format!("{p}.mlp.0.weight"), &[4 * embed_dim, embed_dim])?,
                mlp_fc1_b: w.tensor_f32_checked(&format!("{p}.mlp.0.bias"), &[4 * embed_dim])?,
                mlp_fc2_w: w.tensor_f32_checked(&format!("{p}.mlp.2.weight"), &[embed_dim, 4 * embed_dim])?,
                mlp_fc2_b: w.tensor_f32_checked(&format!("{p}.mlp.2.bias"), &[embed_dim])?,
            });
        }

        Ok(Self {
            vocab_size,
            block_size,
            embed_dim,
            num_heads,
            tok_emb: w.tensor_f32_checked("tok_emb.weight", &[vocab_size, embed_dim])?,
            pos_emb: w.tensor_f32_checked("pos_emb.weight", &[block_size, embed_dim])?,
            blocks,
            ln_f_w: w.tensor_f32_checked("ln_f.weight", &[embed_dim])?,
            ln_f_b: w.tensor_f32_checked("ln_f.bias", &[embed_dim])?,
            head_w: w.tensor_f32_checked("head.weight", &[vocab_size, embed_dim])?,
        })
    }
    
    #[cfg(test)]
    pub fn forward_last_logits(&self, tokens: &[usize]) -> Vec<f32> {
        let t_len = tokens.len().min(self.block_size);
        let tokens = &tokens[tokens.len() - t_len..];
        let c = self.embed_dim;
        let nh = self.num_heads;
        let hd = c / nh;

        // tok_emb + pos_emb -> (T, C)
        let mut x = vec![0.0f32; t_len * c];
        for (t, &tok) in tokens.iter().enumerate() {
            for i in 0..c {
                x[t * c + i] = self.tok_emb[tok * c + i] + self.pos_emb[t * c + i];
            }
        }

        for b in &self.blocks {
            // 1. Causal Self-Attention
            let h = layer_norm(&x, t_len, c, &b.ln1_w, &b.ln1_b, 1e-5);
            let qkv = matmul_2d(&h, t_len, c, &b.qkv_w, 3 * c, None);

            let mut attn_out = vec![0.0f32; t_len * c];
            let scale = 1.0 / (hd as f32).sqrt();

            for head in 0..nh {
                let mut scores = vec![f32::NEG_INFINITY; t_len * t_len];
                for i in 0..t_len {
                    for j in 0..=i {
                        let mut dot = 0.0f32;
                        for d in 0..hd {
                            let q = qkv[i * 3 * c + head * hd + d];
                            let k = qkv[j * 3 * c + c + head * hd + d];
                            dot += q * k;
                        }
                        scores[i * t_len + j] = dot * scale;
                    }
                }
                softmax_rows(&mut scores, t_len, t_len);

                for i in 0..t_len {
                    for d in 0..hd {
                        let mut acc = 0.0f32;
                        for j in 0..=i {
                            let v = qkv[j * 3 * c + 2 * c + head * hd + d];
                            acc += scores[i * t_len + j] * v;
                        }
                        attn_out[i * c + head * hd + d] = acc;
                    }
                }
            }

            let proj = matmul_2d(&attn_out, t_len, c, &b.proj_w, c, None);
            for i in 0..x.len() {
                x[i] += proj[i];
            }

            // 2. MLP
            let h2 = layer_norm(&x, t_len, c, &b.ln2_w, &b.ln2_b, 1e-5);
            let mut fc1 = matmul_2d(&h2, t_len, c, &b.mlp_fc1_w, 4 * c, Some(&b.mlp_fc1_b));
            gelu(&mut fc1);
            let fc2 = matmul_2d(&fc1, t_len, 4 * c, &b.mlp_fc2_w, c, Some(&b.mlp_fc2_b));
            for i in 0..x.len() {
                x[i] += fc2[i];
            }
        }

        let last_norm = layer_norm(&x[(t_len - 1) * c..], 1, c, &self.ln_f_w, &self.ln_f_b, 1e-5);
        matmul_2d(&last_norm, 1, c, &self.head_w, self.vocab_size, None)
    }

    pub fn init_kv_cache(&self) -> KvCache {
        KvCache::new(self.blocks.len(), self.block_size, self.embed_dim)
    }

    pub fn forward_step(&self, token: usize, pos: usize, cache: &mut KvCache) -> Vec<f32> {
        let c = self.embed_dim;
        let nh = self.num_heads;
        let hd = c / nh;
        let seq_len = pos + 1;

        debug_assert!(pos < self.block_size, "pos {pos} >= block_size {}", self.block_size);
        debug_assert_eq!(cache.len, pos, "cache.len {} != pos {pos}", cache.len);
        debug_assert_eq!(cache.d_model, c);

        // tok_emb + pos_emb -> (1, C)
        let mut x = vec![0.0f32; c];
        let tok_off = token * c;
        let pos_off = pos * c;
        for i in 0..c {
            x[i] = self.tok_emb[tok_off + i] + self.pos_emb[pos_off + i];
        }

        let scale = 1.0 / (hd as f32).sqrt();

        for (layer_idx, b) in self.blocks.iter().enumerate() {
            // 1. Causal Self-Attention with KV-cache
            let h = layer_norm(&x, 1, c, &b.ln1_w, &b.ln1_b, 1e-5);
            let qkv = matmul_2d(&h, 1, c, &b.qkv_w, 3 * c, None);

            let k_tok = &qkv[c..2 * c];
            let v_tok = &qkv[2 * c..3 * c];
            cache.append_layer(layer_idx, k_tok, v_tok);

            let mut attn_out = vec![0.0f32; c];
            let k_cache = &cache.k[layer_idx];
            let v_cache = &cache.v[layer_idx];

            for head in 0..nh {
                let q_head = &qkv[head * hd..(head + 1) * hd];
                let mut scores = vec![0.0f32; seq_len];

                for (j, score) in scores.iter_mut().enumerate() {
                    let k_base = j * c + head * hd;
                    let mut dot = 0.0f32;
                    for (d, &q_val) in q_head.iter().enumerate() {
                        dot += q_val * k_cache[k_base + d];
                    }
                    *score = dot * scale;
                }

                softmax_rows(&mut scores, 1, seq_len);

                for d in 0..hd {
                    let mut acc = 0.0f32;
                    for (j, &weight) in scores.iter().enumerate() {
                        let v_val = v_cache[j * c + head * hd + d];
                        acc += weight * v_val;
                    }
                    attn_out[head * hd + d] = acc;
                }
            }

            let proj = matmul_2d(&attn_out, 1, c, &b.proj_w, c, None);
            for i in 0..c {
                x[i] += proj[i];
            }

            // 2. MLP
            let h2 = layer_norm(&x, 1, c, &b.ln2_w, &b.ln2_b, 1e-5);
            let mut fc1 = matmul_2d(&h2, 1, c, &b.mlp_fc1_w, 4 * c, Some(&b.mlp_fc1_b));
            gelu(&mut fc1);
            let fc2 = matmul_2d(&fc1, 1, 4 * c, &b.mlp_fc2_w, c, Some(&b.mlp_fc2_b));
            for i in 0..c {
                x[i] += fc2[i];
            }
        }

        cache.len = seq_len;

        let last_norm = layer_norm(&x, 1, c, &self.ln_f_w, &self.ln_f_b, 1e-5);
        matmul_2d(&last_norm, 1, c, &self.head_w, self.vocab_size, None)
    }
}

pub struct KvCache {
    pub n_layers: usize,
    pub max_seq_len: usize,
    pub d_model: usize,
    pub len: usize,
    /// Shape: [n_layers][max_seq_len * d_model]
    pub k: Vec<Vec<f32>>,
    pub v: Vec<Vec<f32>>,
}

impl KvCache {
    pub fn new(n_layers: usize, max_seq_len: usize, d_model: usize) -> Self {
        let cap = max_seq_len * d_model;
        Self {
            n_layers,
            max_seq_len,
            d_model,
            len: 0,
            k: (0..n_layers).map(|_| vec![0.0; cap]).collect(),
            v: (0..n_layers).map(|_| vec![0.0; cap]).collect(),
        }
    }
    
    #[allow(dead_code)]
    pub fn reset(&mut self) {
        self.len = 0;
    }

    pub fn append_layer(&mut self, layer: usize, k_tok: &[f32], v_tok: &[f32]) {
    debug_assert!(layer < self.n_layers, "layer {layer} >= n_layers {}", self.n_layers);
    debug_assert!(
        self.len < self.max_seq_len,
        "cache len {} >= max_seq_len {}",
        self.len,
        self.max_seq_len
    );
    debug_assert_eq!(k_tok.len(), self.d_model);
    debug_assert_eq!(v_tok.len(), self.d_model);
    let offset = self.len * self.d_model;
    self.k[layer][offset..offset + self.d_model].copy_from_slice(k_tok);
    self.v[layer][offset..offset + self.d_model].copy_from_slice(v_tok);
}
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dummy_model(vocab_size: usize, block_size: usize, embed_dim: usize, num_heads: usize, num_layers: usize) -> TinyGPTModel {
        let mut blocks = Vec::with_capacity(num_layers);
        for _ in 0..num_layers {
            blocks.push(BlockWeights {
                ln1_w: vec![1.0; embed_dim],
                ln1_b: vec![0.0; embed_dim],
                qkv_w: vec![0.01; 3 * embed_dim * embed_dim],
                proj_w: vec![0.01; embed_dim * embed_dim],
                ln2_w: vec![1.0; embed_dim],
                ln2_b: vec![0.0; embed_dim],
                mlp_fc1_w: vec![0.01; 4 * embed_dim * embed_dim],
                mlp_fc1_b: vec![0.0; 4 * embed_dim],
                mlp_fc2_w: vec![0.01; embed_dim * 4 * embed_dim],
                mlp_fc2_b: vec![0.0; embed_dim],
            });
        }
        TinyGPTModel {
            vocab_size,
            block_size,
            embed_dim,
            num_heads,
            tok_emb: vec![0.02; vocab_size * embed_dim],
            pos_emb: vec![0.01; block_size * embed_dim],
            blocks,
            ln_f_w: vec![1.0; embed_dim],
            ln_f_b: vec![0.0; embed_dim],
            head_w: vec![0.02; vocab_size * embed_dim],
        }
    }

    #[test]
    fn forward_step_matches_forward_last_logits() {
        let model = dummy_model(16, 12, 8, 2, 2);
        let tokens = [1usize, 4, 7, 2, 9];

        let expected = model.forward_last_logits(&tokens);

        let mut cache = model.init_kv_cache();
        let mut logits = Vec::new();
        for (pos, &tok) in tokens.iter().enumerate() {
            logits = model.forward_step(tok, pos, &mut cache);
        }
        cache.reset();

        assert_eq!(expected.len(), logits.len());
        let max_diff = expected
            .iter()
            .zip(logits.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_diff < 1e-4, "max_diff={max_diff}");
    }
}
