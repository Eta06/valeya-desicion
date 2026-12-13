"""Pool action, number of selected options and membership within each size separately."""

import torch
import numpy as np


def indices(width):
    labels = np.arange(1, 1 << width)
    count = np.array([int(i).bit_count() - 1 for i in labels], np.int32)
    order = np.argsort(count, kind="stable")
    size = count[order]
    return labels[order], size, np.r_[0, 1 + np.flatnonzero(size[1:] != size[:-1])]


TABLES = {w: indices(w) for w in range(2, 9)}


SIZE = torch.tensor([i.bit_count() for i in range(257)])
SIZE[256] = 0


def descriptors(z, experts, valid):
    z = z.masked_fill(~valid, -1e4).log_softmax(1)
    pred = z.argmax(1)
    vals = z.exp()
    prob = vals.amax(1)
    x = torch.stack(experts, 1).masked_fill(~valid[:, None, :], -1e4).softmax(2)
    strength = x.amax(2)
    votes = (x.argmax(2) == pred[:, None]).float().mean(1)
    gap = vals.topk(2).values.diff(1, dim=1).squeeze(1).neg()
    mass = vals[:, 1:256].sum(1)
    width = (valid[:, 1:256] * SIZE[None, 1:256]).amax(1)
    means = x[:, :, 1:256].sum(2)
    spread = means.amax(1) - means.amin(1)
    cond = vals[:, 1:256] / mass[:, None].clamp_min(1e-10)
    certainty = cond.amax(1)
    density = (cond * SIZE[None, 1:256]).sum(1) / width
    return torch.stack(
        [
            torch.ones_like(prob),
            (pred == 0).float(),
            (pred == 256).float(),
            2 * prob - 1,
            votes - 0.5,
            2 * gap - 1,
            2 * strength.mean(1) - 1,
            spread - 0.5,
            2 * certainty - 1,
            (width - 4) / 2,
            2 * density - 1,
        ],
        1,
    ).clamp(-2, 2)


class SetScores:
    """Condition the exact set distribution on the caller's enabled outcomes."""

    def __init__(self, config):
        self.a, self.b, self.c = (
            np.asarray(v, dtype=np.float64) for v in config["parameters"]
        )
        self.reliability = (
            torch.tensor(config["reliability"], dtype=torch.float32)
            if "reliability" in config
            else None
        )
        n = 3 if self.reliability is not None else 2
        if self.a.shape != (n + 2,) or self.b.shape != (n + 2,) or self.c.shape != (n,):
            raise ValueError("Invalid calibration")

    def one(self, q, width, allow_none, allow_ask):
        ix, size, start = TABLES[width]
        z = q[:, ix].astype(np.float64, copy=False)
        by_count = np.logaddexp.reduceat(z, start, axis=1)
        positive = np.logaddexp.reduce(by_count, axis=1)
        status = np.stack([q[:, 0], positive, q[:, 256]], axis=1)
        if not allow_none:
            status[:, 0] = -1e4
        if not allow_ask:
            status[:, 2] = -1e4
        team = self.a[:-2] @ np.clip(
            status - status.max(axis=1, keepdims=True), -32.0, 0.0
        )
        team[0] = team[0] + self.a[-2] if allow_none else -1e4
        team[2] = team[2] + self.a[-1] if allow_ask else -1e4
        team -= np.logaddexp.reduce(team)
        qty = self.b[:-2] @ np.clip(by_count - positive[:, None], -32.0, 0.0)
        qty[0] += self.b[-2]
        qty[-1] += self.b[-1]
        qty -= np.logaddexp.reduce(qty)
        policy = self.c @ np.clip(z - by_count[:, size], -32.0, 0.0)
        policy -= np.logaddexp.reduceat(policy, start)[size]
        result = np.full(257, -1e4, dtype=np.float32)
        result[0], result[256] = team[0], team[2]
        result[ix] = team[1] + qty[size] + policy
        return result

    def __call__(self, readers, rows):
        q = np.stack([r.numpy() for r in readers], axis=1)
        out = np.empty((len(rows), 257), dtype=np.float32)
        for j, r in enumerate(rows):
            cfg = r["config"]
            out[j] = self.one(
                q[j],
                len(r["choices"]),
                cfg.get("none_of_the_above"),
                cfg.get("ask_clarification"),
            )
        z = torch.from_numpy(out)
        if self.reliability is None:
            return z
        valid = z > -1000.0
        x = descriptors(z, readers, valid)
        scale = (x @ self.reliability).clamp(-1.6, 1.3).exp()
        return (
            (z * scale[:, None])
            .masked_fill(~valid, -1e4)
            .log_softmax(1)
            .masked_fill(~valid, -1e4)
        )
