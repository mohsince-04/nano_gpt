"""Convert weights.pt (TinyGPT) to nano.gguf, described as a GPT-2 model.

Usage: python export_gguf.py [weights.pt] [nano.gguf]
"""

import sys

import gguf
import numpy as np
import torch

NUM_HEADS = 6  # must match train.py


def byte_to_char():
    """GPT-2's printable stand-in for every byte value (space -> 'Ġ', newline -> 'Ċ')."""
    keep = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    table, extra = {}, 0
    for b in range(256):
        if b in keep:
            table[b] = chr(b)
        else:
            table[b] = chr(256 + extra)
            extra += 1
    return table


def main(pt_path="weights.pt", out_path="nano.gguf"):
    ckpt = torch.load(pt_path, map_location="cpu", weights_only=True)
    chars, sd = ckpt["chars"], ckpt["model"]
    if any(ord(c) > 127 for c in chars):
        raise SystemExit("This converter expects an ASCII-only vocabulary")

    vocab, dim = sd["tok_emb.weight"].shape
    ctx = sd["pos_emb.weight"].shape[0]
    layers = 1 + max(int(k.split(".")[1]) for k in sd if k.startswith("blocks."))

    w = gguf.GGUFWriter(out_path, "gpt2")
    w.add_name("nano-cpp")
    w.add_context_length(ctx)
    w.add_embedding_length(dim)
    w.add_feed_forward_length(4 * dim)
    w.add_block_count(layers)
    w.add_head_count(NUM_HEADS)
    w.add_layer_norm_eps(1e-5)
    w.add_file_type(0)  # all float32

    # One token per character, plus the end-of-text token that runtimes expect
    table = byte_to_char()
    tokens = [table[ord(c)] for c in chars] + ["<|endoftext|>"]
    eos = len(tokens) - 1
    w.add_tokenizer_model("gpt2")
    w.add_tokenizer_pre("gpt-2")
    w.add_token_list(tokens)
    w.add_token_types([gguf.TokenType.NORMAL] * vocab + [gguf.TokenType.CONTROL])
    w.add_token_merges([f"{table[0]} {table[1]}"])  # never matches C++ text
    w.add_bos_token_id(eos)
    w.add_eos_token_id(eos)
    w.add_add_bos_token(False)

    def add(name, tensor):
        w.add_tensor(name, np.ascontiguousarray(tensor.numpy(), dtype=np.float32))

    # The extra token borrows the row of a rare character, so it is rarely picked
    rare = chars.index("@") if "@" in chars else 0

    def with_eos(t):
        return torch.cat([t, t[rare : rare + 1]])

    add("token_embd.weight", with_eos(sd["tok_emb.weight"]))
    add("position_embd.weight", sd["pos_emb.weight"])
    add("output.weight", with_eos(sd["head.weight"]))
    add("output_norm.weight", sd["ln_f.weight"])
    add("output_norm.bias", sd["ln_f.bias"])

    names = {
        "ln1": "attn_norm",
        "attn.qkv": "attn_qkv",
        "attn.proj": "attn_output",
        "ln2": "ffn_norm",
        "mlp.0": "ffn_up",
        "mlp.2": "ffn_down",
    }
    for i in range(layers):
        for ours, theirs in names.items():
            weight = sd[f"blocks.{i}.{ours}.weight"]
            bias = sd.get(f"blocks.{i}.{ours}.bias")
            if bias is None:  # GPT-2 has attention biases; yours are simply zero
                bias = torch.zeros(weight.shape[0])
            add(f"blk.{i}.{theirs}.weight", weight)
            add(f"blk.{i}.{theirs}.bias", bias)

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    print(
        f"Wrote {out_path}: vocab={len(tokens)} context={ctx} dim={dim} layers={layers}"
    )


if __name__ == "__main__":
    main(*sys.argv[1:3])
