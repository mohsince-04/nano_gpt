mod model;
mod ops;
mod weights;

use model::TinyGPTModel;
use ops::softmax_rows;
use std::env;
use std::io::{self, Write};
use weights::load_weights_bin;

struct XorShift64(u64);

impl XorShift64 {
    fn next_f32(&mut self) -> f32 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        // Map top 24 bits to [0.0, 1.0)
        ((x >> 40) as f32) / ((1u32 << 24) as f32)
    }
}

fn sample(logits: &[f32], temperature: f32, rng: &mut XorShift64) -> usize {
    if temperature <= 1e-6 {
        return logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap()
            .0;
    }

    let mut scaled: Vec<f32> = logits.iter().map(|&v| v / temperature).collect();
    let n = scaled.len();
    softmax_rows(&mut scaled, 1, n);

    let r = rng.next_f32();
    let mut cdf = 0.0f32;
    for (i, &p) in scaled.iter().enumerate() {
        cdf += p;
        if r <= cdf {
            return i;
        }
    }
    n - 1
}

fn main() -> Result<(), String> {
    let args: Vec<String> = env::args().collect();
    let prompt = args.get(1).map(|s| s.as_str()).unwrap_or("struct ");
    let max_tokens: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(200);
    let temperature: f32 = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(0.8);
    let line_mode = args.get(4).map(|s| s == "line").unwrap_or(false);

    let w = load_weights_bin("weights.bin")?;
    let model = TinyGPTModel::from_weights(&w)?;

    let mut tokens: Vec<usize> = prompt
        .chars()
        .filter_map(|ch| {
            let s = ch.to_string();
            w.vocab.iter().position(|v| v == &s)
        })
        .collect();

    if tokens.is_empty() {
        return Err("prompt contained no characters from vocab".into());
    }

    //let mut rng = XorShift64(42);
    let mut cache = model.init_kv_cache();
    if tokens.len() > model.block_size {
        tokens = tokens[tokens.len() - model.block_size..].to_vec();
    }

    // Prefill all prompt tokens so cache.len == tokens.len() and logits match the last prompt token
    let mut logits = Vec::new();
    for (pos, &tok) in tokens.iter().enumerate() {
        logits = model.forward_step(tok, pos, &mut cache);
    }

    if !line_mode {
    print!("{prompt}");
    }
    io::stdout().flush().unwrap();

    let mut rng = XorShift64(0x9E3779B97F4A7C15);
    for _ in 0..max_tokens {
    // Don't let the model get stuck printing spaces
    let n = tokens.len();
    if n >= 16 && tokens[n - 16..].iter().all(|&t| w.vocab[t] == " ") {
        if let Some(space) = w.vocab.iter().position(|v| v == " ") {
            logits[space] = f32::NEG_INFINITY;
        }
    }
    let next_id = sample(&logits, temperature, &mut rng);
    if line_mode && w.vocab[next_id] == "\n" {
    break;
    }
    tokens.push(next_id);
    print!("{}", w.vocab[next_id]);
    io::stdout().flush().unwrap();

    if cache.len < model.block_size {
        let pos = cache.len;
        logits = model.forward_step(next_id, pos, &mut cache);
    } else {
        // Cache full: restart it with the most recent half of the context
        cache.reset();
        let start = tokens.len() - model.block_size / 2;
        for (pos, &tok) in tokens[start..].iter().enumerate() {
            logits = model.forward_step(tok, pos, &mut cache);
            }
        }
    }

    println!();
    Ok(())
}
