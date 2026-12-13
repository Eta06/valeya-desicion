"""Optional v321 decision path for menus with two ways to decline."""

import math
import torch
from torch import nn
from torch.nn import functional as F
from .direct import (
    SLOTS,
    LENGTH,
    clean,
    pack,
    prepare,
    mention_tensors,
    single_candidates,
    select_span,
    spans,
    batches,
)
from .model import resolve

DIM = 12


def eligible(row):
    c = row["config"]
    return (
        c["selection_mode"] == "single"
        and c.get("none_of_the_above")
        and c.get("ask_clarification")
    )


class OutcomeHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.reduce = nn.Sequential(
            nn.LayerNorm(384), nn.Linear(384, 48), nn.GELU(), nn.Dropout(0.10)
        )
        self.read = nn.Sequential(
            nn.Linear(48 * SLOTS + 5 + DIM, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(0.12),
        )
        self.choice = nn.Sequential(
            nn.Linear(128 * 3 + DIM, 72), nn.GELU(), nn.Linear(72, 1)
        )
        self.status = nn.Sequential(
            nn.Linear(128 * 2 + 2 * DIM, 96),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(96, 3),
        )
        self.cue = nn.Parameter(torch.zeros(3))

    def forward(self, h, attrs, valid, ev):
        x = self.reduce(h).reshape(len(h), 8, -1)
        v = self.read(torch.cat([x, attrs, ev], 2))
        ext = torch.cat([v, ev], 2)
        mean = (ext * valid[:, :, None]).sum(1) / valid.sum(1, keepdim=True)
        peak = ext.masked_fill(~valid[:, :, None], -1e4).amax(1)
        logits = self.status(torch.cat([mean, peak], 1))
        score = self.choice(
            torch.cat([v, v - mean[:, None, :128], v * peak[:, None, :128], ev], 2)
        ).squeeze(-1)
        score += self.cue[0] * ev[:, :, 9] + self.cue[1] * ev[:, :, 2]
        score = score.masked_fill(~valid, -1e4)
        logits = torch.cat(
            [
                logits[:, :2],
                logits[:, 2:] + self.cue[2] * ev[:, :, 9].amax(1, keepdim=True),
            ],
            1,
        )
        status = F.log_softmax(logits, 1)
        return torch.cat([status[:, :2], status[:, 2:] + F.log_softmax(score, 1)], 1)


def outcome(row, z):
    if not eligible(row) or not torch.isfinite(z).all():
        raise ValueError("Invalid clarification result")
    # Choose the status before splitting selection mass between the options.
    size = len(row["choices"])
    scores = z[: 2 + size]
    status = int(
        torch.cat([scores[:2], scores[2:].logsumexp(0, keepdim=True)]).argmax()
    )
    rank = int(scores[2:].argmax())
    index = 2 + rank if status == 2 else status
    selected = [row["choices"][rank]["id"]] if status == 2 else []
    p = scores.softmax(0)
    return dict(
        **resolve(row["config"], selected, status == 1),
        reader="clarification_fallback",
        probability=float(p[index]),
        none_probability=float(p[0]),
        clarify_probability=float(p[1]),
    )


def evidence(row, text, offset, scores, threshold):
    options = single_candidates(row)
    deviation = scores - scores.amax(1, keepdim=True)
    labels = dict(options)
    details = []
    for i in range(len(row["choices"])):
        coords = list(spans(text, offset, labels[i])) if i in labels else []
        rel, l, h = max(
            ((float(deviation[0, l] + deviation[1, h]), l, h) for l, h in coords),
            default=(-40.0, 0, 0),
        )
        details.append((rel, l, h, len(coords)))
    proposal = select_span(row, options, [details[i][0] for i, _ in options], threshold)
    if proposal is not None:
        return proposal, None
    p = scores.softmax(-1)
    peaks = p.amax(1)
    entropy = -(p * torch.log(p.clamp_min(1.0e-12))).sum(1)
    n = max(1, sum(b > a for a, b in offset))
    certainty = 1.0 - float(entropy.mean()) / math.log(max(2, n))
    attrs = []
    for rel, l, h, count in details:
        a = float(p[0, l]) if count else 0.0
        b = float(p[1, h]) if count else 0.0
        attrs.append(
            [
                float(count > 0),
                min(count, 4) / 4,
                max(-1.0, rel / 8),
                a,
                b,
                math.sqrt(a * b),
                float(peaks[0]),
                float(peaks[1]),
                certainty,
                0.0,
                min(1.0, (h - l) / 8),
                min(n, 256) / 256,
            ]
        )
    return None, attrs


def answer(model, rows):
    """Share span extraction with the first pass, then batch only unresolved menus."""
    results = {}
    candidates = [
        r
        for r in rows
        if eligible(r)
        and len(model.tok(r["question"], add_special_tokens=False)["input_ids"])
        <= LENGTH - 16
    ]
    for chunk in batches(candidates, 24):
        texts = [clean(r["text"]) for r in chunk]
        inputs = [
            pack(model.tok, t, clean(r["question"]))
            for r, t in zip(chunk, texts, strict=True)
        ]
        scores = model.span.forward(inputs).float().cpu()
        work = []
        for r, t, (ids, off), z in zip(chunk, texts, inputs, scores, strict=True):
            proposal, features = evidence(r, t, off, z[:, : len(ids)], model.cutoff)
            if proposal is None:
                work.append((r, features))
            else:
                results[r["qid"]] = proposal
        if not work:
            continue
        examples = [prepare(model.tok, r) for r, f in work]
        ids, mask, idx, attr, valid = mention_tensors(
            examples, model.tok.pad_token_id, model.device
        )
        ev = torch.zeros(len(work), 8, DIM)
        for j, (_, f) in enumerate(work):
            ev[j, : len(f)] = torch.tensor(f)
        h = model.clarification_encoder(
            input_ids=ids, attention_mask=mask
        ).last_hidden_state
        v = h.gather(1, idx[:, :, None].expand(-1, -1, h.shape[-1]))
        logits = (
            model.clarification_head(v, attr, valid, ev.to(model.device)).float().cpu()
        )
        for (r, _), z in zip(work, logits, strict=True):
            results[r["qid"]] = outcome(r, z)
    return results
