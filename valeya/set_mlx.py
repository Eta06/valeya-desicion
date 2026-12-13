"""Schedule two widths jointly and keep set probabilities in float32."""

from safetensors import safe_open
import torch
import numpy as np
import mlx.core as mx
from .mlx_encoder import norm, project
from .extended_mlx import lookup
from .set_encoder import NAMES, inputs, Membership
from .extended_encoder import KEY


def view(path, doc=None):
    dtype = mx.float16
    with safe_open(str(path), framework="pt") as f:
        head = Membership(768 if doc is not None else 384)
        head.load_state_dict(
            {k[5:]: f.get_tensor(k) for k in f.keys() if k.startswith("head.")},
            strict=True,
        )
    head.eval().requires_grad_(False)
    d = mx.load(str(path))

    def pair(p, kind=dtype):
        return tuple(d[p + "." + t].astype(kind) for t in ("weight", "bias"))

    if doc is not None:
        emb = doc.emb
        blocks = doc.blocks[:6]
    else:
        emb = (
            d[KEY],
            d["word_scale"],
            d["embeddings.position_embeddings.weight"],
            d["embeddings.token_type_embeddings.weight"][0],
            pair("embeddings.LayerNorm", mx.float32),
        )
        blocks = []
    for j in range(len(blocks), 12):
        p = f"encoder.layer.{j}."
        parts = [pair(p + "attention.self." + q) for q in ("query", "key", "value")]
        qkv = tuple(mx.concatenate(xs, axis=0) for xs in zip(*parts, strict=True))
        blocks.append((qkv, *(pair(p + n) for n in NAMES)))
    mx.eval(emb, blocks)
    return (emb, blocks), head


def encode(ids, valid, emb, blocks):
    x = lookup(ids, emb, blocks[0][0][0].dtype)
    b, n = ids.shape
    dim = x.shape[2]
    mask = valid[:, None, None, :]
    for qkv, out, ln1, up, down, ln2 in blocks:
        y = project(x, qkv).reshape(b, n, 3, 12, dim // 12).transpose(2, 0, 3, 1, 4)
        a = mx.fast.scaled_dot_product_attention(
            y[0], y[1], y[2], scale=(dim // 12) ** -0.5, mask=mask
        )
        z = norm(x + project(a.transpose(0, 2, 1, 3).reshape(b, n, dim), out), ln1)
        u = project(z, up)
        x = norm(z + project(u * (1 + mx.erf(u * 0.7071067811865476)) * 0.5, down), ln2)
    return x.astype(mx.float32)


def gelu(x):
    return x * (1 + mx.erf(x * 0.7071067811865476)) * 0.5


def learned(head):
    d = head.state_dict()
    result = {
        k[:-7]: tuple(mx.array(d[k[:-7] + "." + s].numpy()) for s in ("weight", "bias"))
        for k in d
        if k.endswith(".weight")
    }
    result["constants"] = (
        mx.array(head.judge.bits.numpy()),
        mx.array(head.judge.count.numpy().astype(np.int32)),
    )
    mx.eval(result)
    return result


def classify(x, idx, valid, context, h):
    def mlp(x, p):
        return gelu(norm(project(x, h[p + ".0"]), h[p + ".1"]))

    b, w, m, _ = idx.shape
    batches = mx.arange(b)[:, None, None]
    start, end = idx[..., 0], idx[..., 1]
    present = start > 0
    known = mx.any(present, axis=2)
    values = gelu(project(norm(x, h["local.0"]), h["local.1"]))
    lo, hi = values[batches, start], values[batches, end]
    raw = project(x, h["qa"])
    score = raw[batches, start, 0] + raw[batches, end, 1]
    best = mx.max(mx.where(context[:, :, None], raw, -1e4), axis=1).sum(-1)
    gap = mx.clip(score - best[:, None, None], -16, 0) * 0.25
    matched = mx.max(mx.where(present, score, -1e4), axis=(1, 2), keepdims=True)
    relative = mx.clip(score - matched, -16, 0) * 0.25
    info = mx.stack(
        [
            gap,
            relative,
            mx.clip(score - raw[:, 0].sum(-1)[:, None, None], -12, 12) * 0.25,
            present.astype(mx.float32),
        ],
        axis=-1,
    )
    occ = mlp(mx.concatenate([lo, hi, info], axis=-1), "occurrence")
    sal = project(occ, h["salience"])[..., 0] + 0.5 * gap
    weights = mx.softmax(mx.where(present, sal, -1e4), axis=-1) * present

    def pool(v):
        return (v * weights[..., None]).sum(axis=2)

    details = mx.concatenate(
        [
            pool(info),
            known[..., None].astype(mx.float32),
            mx.minimum(present.sum(2)[..., None].astype(mx.float32) * 0.25, 1.0),
        ],
        axis=-1,
    )
    peak = mx.max(mx.where(present[..., None], occ, -1e4), axis=2) * known[..., None]
    global_ = (values * context[:, :, None]).sum(1) / mx.maximum(
        context.sum(1, keepdims=True), 1
    ).astype(mx.float32)
    features = mx.stack(
        [mx.broadcast_to(f[:, None], (b, w, 128)) for f in (values[:, 0], global_)]
        + [pool(lo), pool(hi), pool(occ), peak, project(details, h["qaevidence"])],
        axis=2,
    )
    hid = gelu(project(norm(features, h["judge.local.0"]), h["judge.local.2"]))
    x = mlp(hid.reshape(b, w, -1), "judge.read") * valid[..., None]
    width = valid.sum(1, keepdims=True).astype(mx.float32)
    avg = x.sum(1) / width
    peak = mx.max(mx.where(valid[:, :, None], x, -1e4), axis=1)
    desc = mx.concatenate([x, x - avg[:, None], peak[:, None] - x], axis=2)
    state = project(x, h["judge.direct"]) + project(
        mlp(desc, "judge.detail.0"), h["judge.detail.1"]
    )
    prob = mx.softmax(state, axis=2) * valid[:, :, None]
    meta = mx.concatenate([avg, peak, prob.sum(1), prob.max(1), width * 0.2], axis=1)
    prior = project(mlp(meta, "judge.support.0"), h["judge.support.1"])
    bits, count = h["constants"]
    logits = (state[:, :, 1] - state[:, :, 0]) @ bits.T + prior[:, count]
    logits = mx.where(
        mx.arange(256)[None]
        < (
            mx.array([1, 2, 4, 8, 16, 32, 64, 128, 256])[
                valid.sum(1, keepdims=True).astype(mx.int32)
            ]
        ),
        logits,
        -1e4,
    )
    uncertain = mx.where(
        valid, state[:, :, 2] - mx.logsumexp(state[:, :, :2], axis=2), -1e4
    )
    pending = prior[:, 9:] + mx.max(uncertain, axis=1, keepdims=True)
    z = logits - mx.logsumexp(logits, axis=1, keepdims=True)
    return mx.concatenate(
        [
            z - mx.logaddexp(pending, mx.zeros_like(pending)),
            -mx.logaddexp(-pending, mx.zeros_like(pending)),
        ],
        axis=1,
    )


def prepare(plan):
    ids, mask, (idx, valid, context) = inputs([plan])
    return (
        mx.array(ids),
        mx.array(mask),
        mx.array(idx.numpy(), dtype=mx.int32),
        mx.array(valid.numpy()),
        mx.array(context.numpy()),
    )


class Readers:
    def __init__(self, root, profile, doc):
        readers = [
            (body, learned(head))
            for body, head in (
                view(root / (profile + ".safetensors"), doc),
                view(root / "mini12.safetensors"),
            )
        ]

        def kernel(a, b):
            result = []
            for (ids, mask, idx, valid, context), ((emb, blocks), h) in zip(
                (a, b), readers, strict=True
            ):
                x = encode(ids, mask, emb, blocks)
                result.append(classify(x, idx, valid, context, h))
            return tuple(result)

        self.kernel = mx.compile(kernel)

    def submit(self, plans):
        values = []
        for left, right in plans:
            x = prepare(left)
            entry = self.kernel(x, x if right is left else prepare(right))
            mx.async_eval(*entry)
            values.append(entry)
        return values

    @staticmethod
    def collect(job):
        mx.eval(job)
        return [
            torch.from_numpy(
                np.asarray(j[0])
                if len(j) == 1
                else np.concatenate(list(map(np.asarray, j)), 0)
            )
            for j in zip(*job, strict=True)
        ]
