# nano_gpt

A small character-level GPT for C++ code completion, built from scratch. It is trained with PyTorch and runs in a hand-written Rust engine, in Ollama and in Neovim. No `nn.Transformer`, no Hugging Face.

It continues code. It does **not** reliably answer questions or write correct logic.

![Summary](https://github.com/user-attachments/assets/ee166a92-ad42-427d-beeb-4819dfd1344e)

## Model

| Setting | Value |
|---|---|
| Parameters | 14,356,992 |
| Layers / heads / embedding size | 8 / 6 / 384 |
| Context | 256 characters |
| Vocabulary | 97 characters |
| Training data | about 12.6 million characters of C++ |
| Final validation loss | 0.776 |

## How it works

```
characters → token + position embeddings
  → 8 × [ x = x + attention(LayerNorm(x))
          x = x + MLP(LayerNorm(x)) ]
  → LayerNorm → linear layer → probabilities for the next character
```

1. `make_corpus_big.py` collects C++ files, removes duplicates and tests, and writes `input.txt`.
2. `train_kaggle.py` trains the model and saves `weights.pt`.
3. `export_bin.py` writes `weights.bin` for the Rust engine.
4. `micro_gpt_rs/` generates text using a KV cache. When the 256-character window fills, it restarts from the last 128.
5. `export_gguf.py` writes `nano.gguf`, described as a GPT-2 model, for Ollama.
6. `nvim/nanogpt.lua` shows suggestions as grey text.

## Project layout

```
├── make_corpus_big.py
├── train_kaggle.py
├── export_bin.py
├── export_gguf.py
├── Modelfile
├── nvim/nanogpt.lua
└── micro_gpt_rs/
    ├── Cargo.toml
    └── src/            main.rs, model.rs, ops.rs, weights.rs
```

## Requirements

- Python 3 with `torch`, `numpy` and `gguf`
- Rust 1.88 or newer
- A GPU for training (a free cloud T4 works)
- Optional: Ollama, Neovim 0.10 or newer

## Setup

```bash
pip install torch numpy gguf
```

### 1. Build the training data

```bash
mkdir -p ~/cpp_data
git clone --depth 1 https://github.com/TheAlgorithms/C-Plus-Plus ~/cpp_data/algorithms
git clone --depth 1 https://github.com/abseil/abseil-cpp ~/cpp_data/abseil
git clone --depth 1 https://github.com/fmtlib/fmt ~/cpp_data/fmt
git clone --depth 1 https://github.com/nlohmann/json ~/cpp_data/json
git clone --depth 1 https://github.com/gabime/spdlog ~/cpp_data/spdlog
git clone --depth 1 https://github.com/catchorg/Catch2 ~/cpp_data/catch2
git clone --depth 1 https://github.com/google/leveldb ~/cpp_data/leveldb
python make_corpus_big.py
```

These projects may have changed since the model was trained, so your text and results can differ slightly.

### 2. Train

```bash
python train_kaggle.py
```

On Kaggle, upload `train_kaggle.py` and `input.txt` as a dataset, select a T4 GPU and use **Save & Run All**. Training runs 20,000 steps, roughly 1–2 hours on a T4. Download `weights.pt` afterwards.

If a `last.pt` file is present, training resumes from it.

### 3. Run in Rust

```bash
python export_bin.py
ln -sf ../weights.bin micro_gpt_rs/weights.bin
cd micro_gpt_rs
cargo test --release
cargo run --release -- 'for (int i = 0; ' 120 0.2
```

Arguments: prompt, number of characters, temperature, and optionally `line` to stop at the end of the line.

### 4. Run in Ollama

From the project folder, with this `Modelfile`:

```
FROM ./nano.gguf
TEMPLATE "{{ .Prompt }}"
PARAMETER num_ctx 256
PARAMETER num_predict 40
PARAMETER temperature 0.2
```

```bash
python export_gguf.py
ollama create nano-cpp -f Modelfile
ollama run nano-cpp 'for (int i = 0; '
```

### 5. Use in Neovim

Build the Rust program first (step 3). Set `dir` at the top of `nvim/nanogpt.lua` to the full path of your `micro_gpt_rs` folder, then:

```bash
mkdir -p ~/.config/nvim/plugin
cp nvim/nanogpt.lua ~/.config/nvim/plugin/
```

In a `.cpp` file, pause at the end of a line to see a suggestion.

| Key | Action |
|---|---|
| Tab | Accept the suggestion |
| Ctrl-L | Ask for a suggestion now |
| Keep typing | Ignore it |

## Limitations

- Suggestions can be wrong. Read and compile them.
- It sees only a short window of your code.
- The converter and Rust engine assume this model design. `export_gguf.py` expects 6 attention heads and an ASCII vocabulary.

## Training data credits

[TheAlgorithms/C-Plus-Plus](https://github.com/TheAlgorithms/C-Plus-Plus), [Abseil](https://github.com/abseil/abseil-cpp), [{fmt}](https://github.com/fmtlib/fmt), [JSON for Modern C++](https://github.com/nlohmann/json), [spdlog](https://github.com/gabime/spdlog), [Catch2](https://github.com/catchorg/Catch2) and [LevelDB](https://github.com/google/leveldb), each under its own license.
