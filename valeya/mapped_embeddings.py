"""Read-only storage for the two lookup-only 4-bit input tables of the pinned E4B."""

import json
from pathlib import Path
import numpy as np

NAMES = ("embed_tokens", "embed_tokens_per_layer")
PREFIX = "language_model.model."
FIELDS = {
    "weight": ("U32", "<u4"),
    "scales": ("BF16", "<u2"),
    "biases": ("BF16", "<u2"),
}


def layout(file):
    f = Path(file)
    size = f.stat().st_size
    with f.open("rb") as r:
        n = int.from_bytes(r.read(8), "little")
        if not (2 < n < 8 * 1024**2 and n + 8 < size):
            raise ValueError("Invalid header")
        data = json.loads(r.read(n))
    entries = {k: v for k, v in data.items() if k != "__metadata__"}
    offsets = sorted([tuple(v["data_offsets"]) for v in entries.values()])
    if (
        offsets[0][0] != 0
        or offsets[-1][-1] != size - 8 - n
        or any(x >= y for x, y in offsets)
        or any(a[1] != b[0] for a, b in zip(offsets, offsets[1:]))
    ):
        raise ValueError("Broken safetensors extents")
    return 8 + n, entries


def describe(file):
    head, entries = layout(file)
    parts = dict(
        header=head, tables=0, first=0, last=0, other_text=0, audio=0, vision=0
    )
    for name, v in entries.items():
        a, b = v["data_offsets"]
        if name.startswith(PREFIX + "layers."):
            kind = "first" if int(name.split(".")[3]) < 24 else "last"
        elif any(name.startswith(PREFIX + n + ".") for n in NAMES):
            kind = "tables"
        elif name.startswith(PREFIX):
            kind = "other_text"
        elif name.startswith(("vision_tower.", "embed_vision.")):
            kind = "vision"
        elif name.startswith(("audio_tower.", "embed_audio.")):
            kind = "audio"
        else:
            raise ValueError("Unknown tower")
        parts[kind] += b - a
    if sum(parts.values()) != Path(file).stat().st_size:
        raise ValueError("Accounting")
    return parts


class Embedding:
    def __init__(self, file, name, vocab, dims):
        if name not in NAMES or vocab <= 0 or dims <= 0 or dims % 64:
            raise ValueError("Shape")
        self.path = Path(file)
        self.dims = dims
        self.num_embeddings = vocab
        header, entries = layout(file)
        self.tables = {}
        self.offsets = {}
        for key, (dt, raw) in FIELDS.items():
            meta = entries[PREFIX + name + "." + key]
            lo, hi = meta["data_offsets"]
            shape = (vocab, dims // (8 if key == "weight" else 64))
            if (
                meta["dtype"] != dt
                or tuple(meta["shape"]) != shape
                or hi - lo != shape[0] * shape[1] * np.dtype(raw).itemsize
            ):
                raise ValueError("Quantization layout")
            self.offsets[key] = header + lo
            self.tables[key] = np.memmap(
                self.path, dtype=raw, mode="r", shape=shape, offset=header + lo
            )
        self.row_bytes = sum(v.strides[0] for v in self.tables.values())

    def __call__(self, x):
        import mlx.core as mx

        ids = np.asarray(x)
        if (
            not np.issubdtype(ids.dtype, np.integer)
            or not ids.size
            or ids.min() < 0
            or ids.max() >= self.num_embeddings
        ):
            raise ValueError("Input id")
        idx, inv = np.unique(ids.reshape(-1), return_inverse=True)
        blocks = [mx.array(np.asarray(self.tables[t][idx])) for t in FIELDS]
        w, s, b = blocks
        decoded = mx.dequantize(
            w,
            s.view(mx.bfloat16),
            b.view(mx.bfloat16),
            group_size=64,
            bits=4,
            mode="affine",
        )
        return decoded[mx.array(inv.reshape(ids.shape), dtype=mx.int32)]


def install(enc, file):
    cfg = enc.config
    sizes = (cfg.hidden_size, cfg.num_hidden_layers * cfg.hidden_size_per_layer_input)
    if (
        sizes != (2560, 10752)
        or cfg.vocab_size != cfg.vocab_size_per_layer_input
        or cfg.vocab_size != 262144
    ):
        raise ValueError("Unexpected E4B vocabulary")
    for name, n in zip(NAMES, sizes, strict=True):
        table = getattr(enc, name)
        if table.bits != 4 or table.group_size != 64 or table.mode != "affine":
            raise ValueError("Quantization")
        setattr(enc, name, Embedding(file, name, cfg.vocab_size, n))
    if (
        sum(getattr(enc, k).row_bytes for k in NAMES) * cfg.vocab_size
        != describe(file)["tables"]
    ):
        raise ValueError("Table count")
