pub fn matmul_2d(
    x: &[f32],      // (rows, in_dim)
    rows: usize,
    in_dim: usize,
    w: &[f32],      // (out_dim, in_dim) — PyTorch nn.Linear layout
    out_dim: usize,
    bias: Option<&[f32]>,
) -> Vec<f32> {
    let mut out = vec![0.0; rows * out_dim];
    for r in 0..rows {
        let x_row = &x[r * in_dim..(r + 1) * in_dim];
        for o in 0..out_dim {
            let w_row = &w[o * in_dim..(o + 1) * in_dim];
            let mut acc = 0.0f32;
            for i in 0..in_dim {
                acc += x_row[i] * w_row[i];
            }
            if let Some(b) = bias {
                acc += b[o];
            }
            out[r * out_dim + o] = acc;
        }
    }
    out
}

pub fn layer_norm(x: &[f32], rows: usize, dim: usize, weight: &[f32], bias: &[f32], eps: f32) -> Vec<f32> {
    let mut out = vec![0.0; rows * dim];
    for r in 0..rows {
        let row = &x[r * dim..(r + 1) * dim];
        let mean = row.iter().sum::<f32>() / dim as f32;
        let var = row.iter().map(|v| {
            let d = v - mean;
            d * d
        }).sum::<f32>() / dim as f32;
        let inv_std = 1.0 / (var + eps).sqrt();
        for c in 0..dim {
            out[r * dim + c] = (row[c] - mean) * inv_std * weight[c] + bias[c];
        }
    }
    out
}

// Exact GELU, same formula as PyTorch's default nn.GELU()
pub fn gelu(x: &mut [f32]) {
    for v in x.iter_mut() {
        *v *= 0.5 * (1.0 + libm::erff(*v * std::f32::consts::FRAC_1_SQRT_2));
    }
}

pub fn softmax_rows(scores: &mut [f32], rows: usize, cols: usize) {
    for r in 0..rows {
        let row = &mut scores[r * cols..(r + 1) * cols];
        let max_val = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut sum = 0.0f32;
        for v in row.iter_mut() {
            *v = (*v - max_val).exp();
            sum += *v;
        }
        let inv = 1.0 / sum;
        for v in row.iter_mut() {
            *v *= inv;
        }
    }
}
