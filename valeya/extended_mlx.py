"""MLX kernels for the two optional v378 readers."""

import mlx.core as mx
import numpy as np
import torch
from .mlx_encoder import norm, project
from .extended_encoder import KEY, DEPTH, HIDDEN


def tensors(source):
    dtype = mx.float16
    d = mx.load(str(source))

    def w(key, kind=dtype):
        return d[key].astype(kind)

    def pair(p, kind=dtype):
        return (w(p + ".weight", kind), w(p + ".bias", kind))

    words = d[KEY]
    scales = d["word_scale"]
    if (
        words.shape != (250002, 768)
        or words.dtype != mx.int8
        or scales.shape != (250002, 1)
    ):
        raise ValueError("Bad embeddings")
    emb = (
        words,
        scales,
        w("embeddings.position_embeddings.weight", mx.float32),
        w("embeddings.token_type_embeddings.weight", mx.float32)[0],
        pair("embeddings.LayerNorm", mx.float32),
    )
    blocks = []
    for j in range(DEPTH):
        p = f"encoder.layer.{j}."
        qkv = tuple(
            mx.concatenate(
                [
                    w(p + "attention.self." + q + "." + t)
                    for q in ("query", "key", "value")
                ],
                axis=0,
            )
            for t in ("weight", "bias")
        )
        blocks.append(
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
    mx.eval(emb, blocks)
    return emb, blocks


def lookup(ids, emb, dt):
    words, scales, pos, token, ln = emb
    p = mx.cumsum((ids != 1).astype(mx.int32), axis=1) * (ids != 1) + 1
    x = words[ids].astype(mx.float32)
    x = x * scales[ids]
    return norm((x + token) + pos[p], ln).astype(dt)


def layers(ids, valid, emb, blocks):
    x = lookup(ids, emb, blocks[0][0][0].dtype)
    b, n = ids.shape
    mask = valid[:, None, None, :]
    for qkv, out, ln1, up, down, ln2 in blocks:
        y = project(x, qkv).reshape(b, n, 3, 12, 64).transpose(2, 0, 3, 1, 4)
        a = mx.fast.scaled_dot_product_attention(
            y[0], y[1], y[2], scale=0.125, mask=mask
        )
        z = norm(x + project(a.transpose(0, 2, 1, 3).reshape(b, n, HIDDEN), out), ln1)
        u = project(z, up)
        u = u * (1 + mx.erf(u * 0.7071067811865476)) * 0.5
        x = norm(z + project(u, down), ln2)
    return x


@mx.compile
def span(ids, emb, blocks, out):
    return project(layers(ids, ids != 1, emb, blocks).astype(mx.float32), out)


@mx.compile
def pool(ids, valid, emb, blocks):
    x = layers(ids, valid, emb, blocks).astype(mx.float32)
    return (x * valid[:, :, None]).sum(1) / valid.sum(1, keepdims=True)


class MLXEncoder:
    def __init__(self, file, *, span_head=None):
        self.emb, self.blocks = tensors(file)
        self.output = None
        if span_head is not None:
            self.output = tuple(
                mx.array(p.detach().cpu().numpy())
                for p in (span_head.weight, span_head.bias)
            )
            mx.eval(self.output)

    def __call__(self, ids, valid):
        ids = mx.array(ids, dtype=mx.int32)
        if self.output is not None:
            x = span(ids, self.emb, self.blocks, self.output)
        else:
            x = pool(ids, mx.array(valid, dtype=mx.bool_), self.emb, self.blocks)
        mx.eval(x)
        return torch.from_numpy(np.asarray(x))
