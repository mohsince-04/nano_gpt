import struct
import torch

MAGIC = b"NGPT0001"


def main(pt_path="weights.pt", bin_path="weights.bin"):
    ckpt = torch.load(pt_path, map_location="cpu")
    chars = ckpt["chars"]
    state = ckpt["model"]

    vocab_size, embed_dim = state["tok_emb.weight"].shape
    block_size, _ = state["pos_emb.weight"].shape
    num_layers = max(int(k.split(".")[1]) for k in state if k.startswith("blocks.")) + 1
    num_heads = ckpt.get("num_heads", 6)

    tensors = [(k, v.detach().contiguous().to(torch.float32)) for k, v in state.items()]

    with open(bin_path, "wb") as f:
        f.write(MAGIC)
        f.write(
            struct.pack(
                "<7I",
                vocab_size,
                block_size,
                embed_dim,
                num_heads,
                num_layers,
                len(tensors),
                0,
            )
        )

        for ch in chars:
            raw = ch.encode("utf-8")
            f.write(struct.pack("<I", len(raw)))
            f.write(raw)

        for name, t in tensors:
            nb = name.encode("utf-8")
            f.write(struct.pack("<I", len(nb)))
            f.write(nb)
            f.write(struct.pack("<I", t.ndim))
            f.write(struct.pack(f"<{t.ndim}I", *t.shape))
            f.write(t.numpy().astype("<f4", copy=False).tobytes(order="C"))

    print(
        f"Exported {bin_path}: {len(tensors)} tensors (vocab={vocab_size}, block={block_size}, dim={embed_dim}, layers={num_layers})"
    )


if __name__ == "__main__":
    main()
