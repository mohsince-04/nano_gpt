"""Train the 14M-parameter TinyGPT. Writes weights.pt (best) and last.pt (for resuming)."""

import glob
import math
import os
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

BATCH_SIZE, BLOCK_SIZE = 64, 256
EMBED_DIM, NUM_HEADS, NUM_LAYERS = 384, 6, 8
DROPOUT, LR, WARMUP = 0.1, 6e-4, 500
STEPS = int(os.environ.get("STEPS", 20000))
EVERY = int(os.environ.get("EVERY", 500))
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def find(name, required=True):
    """Look in the current folder first, then in attached Kaggle datasets."""
    if os.path.exists(name):
        return name
    hits = sorted(glob.glob(f"/kaggle/input/**/{name}", recursive=True))
    if hits:
        return hits[0]
    if required:
        raise SystemExit(f"Cannot find {name}")
    return None


class CausalSelfAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.head_dim = EMBED_DIM // NUM_HEADS
        self.qkv = nn.Linear(EMBED_DIM, 3 * EMBED_DIM, bias=False)
        self.proj = nn.Linear(EMBED_DIM, EMBED_DIM, bias=False)
        mask = torch.tril(torch.ones(BLOCK_SIZE, BLOCK_SIZE))
        self.register_buffer("mask", mask.view(1, 1, BLOCK_SIZE, BLOCK_SIZE))

    def forward(self, x):
        B, T, C = x.shape
        qkv = self.qkv(x).view(B, T, 3, NUM_HEADS, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        att = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        att = att.masked_fill(self.mask[:, :, :T, :T] == 0, float("-inf"))
        out = F.softmax(att, dim=-1) @ v
        return self.proj(out.transpose(1, 2).contiguous().view(B, T, C))


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.ln1 = nn.LayerNorm(EMBED_DIM)
        self.attn = CausalSelfAttention()
        self.ln2 = nn.LayerNorm(EMBED_DIM)
        self.mlp = nn.Sequential(
            nn.Linear(EMBED_DIM, 4 * EMBED_DIM),
            nn.GELU(),
            nn.Linear(4 * EMBED_DIM, EMBED_DIM),
        )

    def forward(self, x):
        x = x + F.dropout(self.attn(self.ln1(x)), DROPOUT, self.training)
        return x + F.dropout(self.mlp(self.ln2(x)), DROPOUT, self.training)


class TinyGPT(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, EMBED_DIM)
        self.pos_emb = nn.Embedding(BLOCK_SIZE, EMBED_DIM)
        self.blocks = nn.Sequential(*[Block() for _ in range(NUM_LAYERS)])
        self.ln_f = nn.LayerNorm(EMBED_DIM)
        self.head = nn.Linear(EMBED_DIM, vocab_size, bias=False)
        for name, m in self.named_modules():
            if isinstance(m, (nn.Linear, nn.Embedding)):
                residual = name.endswith(("attn.proj", "mlp.2"))
                std = 0.02 / math.sqrt(2 * NUM_LAYERS) if residual else 0.02
                nn.init.normal_(m.weight, 0.0, std)
                if isinstance(m, nn.Linear) and m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, idx):
        pos = torch.arange(idx.shape[1], device=idx.device)
        x = self.blocks(self.tok_emb(idx) + self.pos_emb(pos))
        return self.head(self.ln_f(x))


def main():
    torch.manual_seed(42)
    with open(find("input.txt"), encoding="utf-8") as f:
        text = f.read()
    chars = sorted(set(text))
    stoi = {c: i for i, c in enumerate(chars)}
    data = torch.tensor([stoi[c] for c in text], dtype=torch.long)
    split = int(0.9 * len(data))
    splits = {"train": data[:split], "val": data[split:]}

    def batch(name):
        src = splits[name]
        ix = torch.randint(len(src) - BLOCK_SIZE - 1, (BATCH_SIZE,)).tolist()
        x = torch.stack([src[i : i + BLOCK_SIZE] for i in ix])
        y = torch.stack([src[i + 1 : i + BLOCK_SIZE + 1] for i in ix])
        return x.to(DEVICE), y.to(DEVICE)

    model = TinyGPT(len(chars)).to(DEVICE)
    decay = [p for p in model.parameters() if p.dim() >= 2]
    other = [p for p in model.parameters() if p.dim() < 2]
    opt = torch.optim.AdamW(
        [
            {"params": decay, "weight_decay": 0.1},
            {"params": other, "weight_decay": 0.0},
        ],
        lr=LR,
    )
    use_amp = DEVICE == "cuda"  # mixed precision: much faster on a GPU
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    def loss_on(name):
        x, y = batch(name)
        with torch.autocast(DEVICE, dtype=torch.float16, enabled=use_amp):
            logits = model(x)
            return F.cross_entropy(logits.view(-1, len(chars)), y.view(-1))

    start, best = 0, float("inf")
    last = find("last.pt", required=False)
    if last:
        ck = torch.load(last, map_location=DEVICE, weights_only=True)
        assert ck["chars"] == chars, "last.pt was trained on a different character set"
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        scaler.load_state_dict(ck["scaler"])
        start, best = ck["step"], ck["best"]
        print(f"resuming from step {start}")

    print(
        f"device={DEVICE} params={sum(p.numel() for p in model.parameters()):,}",
        flush=True,
    )
    t0 = time.time()
    for step in range(start + 1, STEPS + 1):
        warm = min(1.0, step / WARMUP)
        cosine = 0.1 + 0.45 * (1 + math.cos(math.pi * step / STEPS))
        for g in opt.param_groups:
            g["lr"] = LR * warm * cosine

        loss = loss_on("train")
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()

        if step % 100 == 0 and step <= start + 100:
            per_step = (time.time() - t0) / (step - start)
            print(
                f"about {per_step * (STEPS - step) / 3600:.1f} hours left", flush=True
            )

        if step % EVERY == 0 or step == STEPS:
            model.eval()
            with torch.no_grad():
                res = {
                    n: sum(loss_on(n).item() for _ in range(50)) / 50 for n in splits
                }
            model.train()
            print(
                f"step={step:6d}  train={res['train']:.4f}  val={res['val']:.4f}",
                flush=True,
            )
            if res["val"] < best:
                best = res["val"]
                torch.save({"model": model.state_dict(), "chars": chars}, "weights.pt")
            torch.save(
                {
                    "model": model.state_dict(),
                    "chars": chars,
                    "opt": opt.state_dict(),
                    "scaler": scaler.state_dict(),
                    "step": step,
                    "best": best,
                },
                "last.pt",
            )


if __name__ == "__main__":
    main()
