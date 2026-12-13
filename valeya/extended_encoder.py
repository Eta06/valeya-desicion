"""Read v378's content-verified, row-quantized encoders without remote model code."""

from safetensors import safe_open
from safetensors.torch import load_file
import torch
from torch.nn import functional as F

KEY = "embeddings.word_embeddings.weight"
DEPTH = 12
HIDDEN = 768


def encoder(file, head, device, *, span=False):
    with safe_open(str(file), framework="pt") as fp:
        head.load_state_dict(
            {k[5:]: fp.get_tensor(k) for k in fp.keys() if k.startswith("head.")},
            strict=True,
        )
    head.eval().requires_grad_(False)
    if device == "mlx":
        from .extended_mlx import MLXEncoder

        return MLXEncoder(file, span_head=head if span else None)
    return TorchEncoder(file, device, span_head=head if span else None)


def _norm(x, pair):
    return F.layer_norm(x, (HIDDEN,), *pair, eps=1e-5)


class TorchEncoder:
    """Gather only the requested token vectors. Compute with FP32 on PyTorch."""

    def __init__(self, file, device, *, span_head=None):
        self.device = device
        d = load_file(str(file))
        self.words = d.pop(KEY).to(device)
        self.scales = d.pop("word_scale").to(device)
        if (
            self.words.shape != (250002, HIDDEN)
            or self.words.dtype != torch.int8
            or self.scales.shape != (250002, 1)
        ):
            raise ValueError("Invalid word table")

        def pair(p):
            return tuple(
                d.pop(p + "." + t).to(device=device, dtype=torch.float32)
                for t in ("weight", "bias")
            )

        self.position = d.pop("embeddings.position_embeddings.weight").to(device)
        self.kind = d.pop("embeddings.token_type_embeddings.weight")[0].to(device)
        self.normalization = pair("embeddings.LayerNorm")
        self.blocks = []
        for j in range(DEPTH):
            p = f"encoder.layer.{j}."
            parts = [pair(p + "attention.self." + q) for q in ("query", "key", "value")]
            qkv = tuple(torch.cat(t, dim=0) for t in zip(*parts, strict=True))
            self.blocks.append(
                (
                    qkv,
                    *[
                        pair(p + n)
                        for n in (
                            "attention.output.dense",
                            "attention.output.LayerNorm",
                            "intermediate.dense",
                            "output.dense",
                            "output.LayerNorm",
                        )
                    ],
                )
            )
        self.span = None if span_head is None else span_head.to(device)

    def __call__(self, ids, valid):
        ids = torch.as_tensor(ids, dtype=torch.long, device=self.device)
        valid = torch.as_tensor(valid, dtype=torch.bool, device=self.device)
        used = ids.ne(1)
        positions = used.int().cumsum(1) * used + 1
        word = self.words[ids].float() * self.scales[ids]
        x = _norm((word + self.kind) + self.position[positions], self.normalization)
        b, n = ids.shape
        mask = valid[:, None, None, :]
        for qkv, out, n1, up, down, n2 in self.blocks:
            q, k, v = F.linear(x, *qkv).reshape(b, n, 3, 12, 64).permute(2, 0, 3, 1, 4)
            a = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
            h = _norm(x + F.linear(a.transpose(1, 2).reshape(b, n, HIDDEN), *out), n1)
            x = _norm(h + F.linear(F.gelu(F.linear(h, *up)), *down), n2)
        if self.span is not None:
            return self.span(x).float().cpu()
        return (
            ((x * valid[:, :, None]).sum(1) / valid.sum(1, keepdim=True)).float().cpu()
        )
