"""Optional MLX forward pass for the pinned MiniLMv2 encoder on Apple silicon.

All heads, token offsets, probability calibration and action constraints still run
through DirectModel. Parameters come from its verified, fully restored state.
"""

from contextlib import contextmanager
from types import SimpleNamespace
import numpy as np
import torch
import mlx.core as mx


@contextmanager
def inference_cache(limit_mib=512):
    """Bound reusable MLX buffers in a dedicated inference worker.

    MLX owns a process-wide allocator. Use once around the worker's full
    lifetime, outside any concurrent request handlers. This does not limit
    the memory required for live weights or computations.
    """
    if type(limit_mib) is not int or limit_mib < 0:
        raise ValueError("Supply a nonnegative integer cache size in MiB")
    requested = limit_mib * 1024**2
    previous = mx.set_cache_limit(requested)
    try:
        if previous < requested:
            mx.set_cache_limit(previous)
        yield
    finally:
        mx.set_cache_limit(previous)


def parameters(module):
    return tuple(
        mx.array(t.detach().cpu().numpy()) for t in (module.weight, module.bias)
    )


def project(x, p):
    return mx.addmm(p[1], x, p[0].T)


def norm(x, p):
    return mx.fast.layer_norm(x, p[0], p[1], eps=1e-5)


def attention_block(module):
    a = module.attention
    q, k, v = [parameters(getattr(a.self, k)) for k in ("query", "key", "value")]
    qkv = tuple(mx.concatenate([q[i], k[i], v[i]]) for i in range(2))
    return (
        qkv,
        parameters(a.output.dense),
        parameters(a.output.LayerNorm),
        parameters(module.intermediate.dense),
        parameters(module.output.dense),
        parameters(module.output.LayerNorm),
    )


def encode(hidden, mask, params):
    b, n, _ = hidden.shape
    qkv, out, n1, up, down, n2 = params
    y = project(hidden, qkv).reshape(b, n, 3, 12, 32).transpose(2, 0, 3, 1, 4)
    q, k, v = [y[i] for i in range(3)]
    a = mx.fast.scaled_dot_product_attention(q, k, v, scale=32 ** (-0.5), mask=mask)
    a = a.transpose(0, 2, 1, 3).reshape(b, n, 384)
    z = norm(project(a, out) + hidden, n1)
    y = project(z, up)
    y = y * (1 + mx.erf(y * 0.7071067811865476)) * 0.5
    return norm(project(y, down) + z, n2)


@mx.compile
def forward(ids, mask, embeddings, layers):
    words, positions, token_type, ln = embeddings
    # XLM-R gives padding tokens position 1. Real tokens start at position 2.
    valid = ids != 1
    pos = mx.cumsum(valid.astype(mx.int32), axis=1) * valid + 1
    h = norm((words[ids] + token_type) + positions[pos], ln)
    for layer in layers:
        h = encode(h, mask[:, None, None, :], layer)
    return h


class Encoder:
    """Implement just the interface required by the four Valeya readers."""

    def __init__(self, model, cache):
        c = model.config
        shape = (
            c.hidden_size,
            c.intermediate_size,
            c.num_attention_heads,
            c.num_hidden_layers,
            c.pad_token_id,
            c.layer_norm_eps,
            c.hidden_act,
            c.type_vocab_size,
        )
        if shape != (384, 1536, 12, 6, 1, 1e-5, "gelu", 1):
            raise ValueError("Unexpected MiniLMv2 configuration")
        emb = model.embeddings
        if emb not in cache:
            cache[emb] = (
                mx.array(emb.word_embeddings.weight.detach().numpy()),
                mx.array(emb.position_embeddings.weight.detach().numpy()),
                mx.array(emb.token_type_embeddings.weight.detach().numpy()[0]),
                parameters(emb.LayerNorm),
            )
        self.embeddings = cache[emb]
        self.layers = []
        for layer in model.encoder.layer:
            if layer not in cache:
                cache[layer] = attention_block(layer)
            self.layers.append(cache[layer])
        mx.eval(self.embeddings, self.layers)

    def eval(self):
        return self

    def __call__(self, *, input_ids, attention_mask):
        ids = mx.array(input_ids.numpy().astype(np.int32, copy=False))
        mask = mx.array(attention_mask.numpy().astype(bool, copy=False))
        x = forward(ids, mask, self.embeddings, self.layers)
        mx.eval(x)
        return SimpleNamespace(last_hidden_state=torch.from_numpy(np.asarray(x)))


def install(model):
    # Share the large embedding table and common layers across all readers.
    cache = {}
    model.mentions = Encoder(model.mentions, cache)
    model.enc = Encoder(model.enc, cache)
    model.span.enc = Encoder(model.span.enc, cache)
    if hasattr(model, "clarification_encoder"):
        model.clarification_encoder = Encoder(model.clarification_encoder, cache)
