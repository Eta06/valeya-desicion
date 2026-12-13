"""Document cross-checks and subset scores for explicitly named emotion menus."""

from itertools import combinations
import math
import re
import unicodedata
import numpy as np
import torch
from torch import nn
from tokenizers import Tokenizer
from transformers import AutoTokenizer
from .direct import pack, spans, batches
from .contrast import _prior, _shared, _matrix
from .extended_encoder import encoder, HIDDEN

LABELS = {
    "en": [
        "anger",
        "anticipation",
        "disgust",
        "fear",
        "joy",
        "love",
        "optimism",
        "pessimism",
        "sadness",
        "surprise",
        "trust",
    ],
    "es": [
        "ira",
        "expectación",
        "asco",
        "miedo",
        "alegría",
        "amor",
        "optimismo",
        "pesimismo",
        "tristeza",
        "sorpresa",
        "confianza",
    ],
    "ar": [
        "الغضب",
        "الترقب",
        "الاشمئزاز",
        "الخوف",
        "الفرح",
        "الحب",
        "التفاؤل",
        "التشاؤم",
        "الحزن",
        "المفاجأة",
        "الثقة",
    ],
}
VOCAB = {w: (lang, i) for lang, words in LABELS.items() for i, w in enumerate(words)}


def interpret(choices):
    lang = None
    ix = []
    for o in choices:

        def norm(t):
            return unicodedata.normalize("NFKC", t).strip().casefold()

        key = norm(o["label"])
        if key not in VOCAB or norm(o.get("description", "")) not in ("", key):
            return None
        language, j = VOCAB[key]
        if (lang is not None and lang != language) or j in ix:
            return None
        ix.append(j)
        lang = language
    if not 2 <= len(ix) <= 8:
        return None
    return lang, ix


TOPIC = re.compile(
    r"\b(emotion\w*|feeling\w*|sentiment\w*|emocion\w*|emoción\w*|sentimient\w*)\b|مشاعر|عواطف|شعور",
    re.I,
)


def scope(row):
    cfg = row["config"]
    if (
        cfg.get("selection_mode") != "multiple"
        or not cfg.get("none_of_the_above")
        or not TOPIC.search(row["question"])
    ):
        return None
    return interpret(row["choices"])


class Energy(nn.Module):
    """Joint energies for 2**11 overlapping label sets."""

    def __init__(self):
        super().__init__()
        self.decision = nn.Sequential(
            nn.LayerNorm(HIDDEN), nn.Identity(), nn.Linear(HIDDEN, 11)
        )
        self.interactions = nn.Parameter(torch.zeros(55))
        bits = ((torch.arange(2048)[:, None] >> torch.arange(11)[None, :]) & 1).float()
        i, j = zip(*combinations(range(11), 2))
        self.register_buffer("bits", bits.T.contiguous(), persistent=False)
        self.register_buffer(
            "pair", (bits[:, i] * bits[:, j]).T.contiguous(), persistent=False
        )

    def forward(self, x):
        return self.decision(x) @ self.bits + self.interactions[None, :] @ self.pair


class Emotions:
    def __init__(self, folder, cfg, device):
        self.tok = Tokenizer.from_file(str(folder / "tokenizer.json"))
        self.cfg = cfg
        self.head = Energy()
        self.model = encoder(folder / "encoder.safetensors", self.head, device)
        self.counts = self.head.bits.sum(0)
        self.bits = self.head.bits.T.long()

    def joint(self, text):
        token_ids = self.tok.encode(text).ids
        if len(token_ids) > 512:
            return None
        n = 8 * ((len(token_ids) + 7) // 8)
        ids = np.ones((1, n), dtype=np.int32)
        ids[0, : len(token_ids)] = token_ids
        valid = np.arange(n)[None, :] < len(token_ids)
        z = self.head(self.model(ids, valid))[0]
        return (
            (z + self.cfg["offset"] * self.counts) / self.cfg["temperature"]
        ).softmax(0)

    def project(self, posterior, subset):
        """Sum over unoffered labels, then calibrate the empty set."""
        mapping = (
            self.bits[:, subset] * (1 << torch.arange(len(subset)))[None, :]
        ).sum(1)
        p = torch.zeros(257).scatter_add_(0, mapping, posterior)
        logits = p.clamp(min=1e-30).log() * self.cfg["scale"]
        logits[0] += self.cfg["bias"]
        return logits.masked_fill(p == 0, -1e4).softmax(-1)


class Documents:
    def __init__(self, folder, cfg, device):
        self.tok = AutoTokenizer.from_pretrained(
            str(folder), use_fast=True, local_files_only=True, trust_remote_code=False
        )
        if not self.tok.is_fast:
            raise ValueError("Token offsets require a fast tokenizer")
        self.assignment = (cfg["coef"], cfg["intercept"])
        self.model = encoder(
            folder / "encoder.safetensors", nn.Linear(HIDDEN, 2), device, span=True
        )

    def forward(self, packed):
        n = 8 * ((max(len(u) for u, _ in packed) + 7) // 8)
        ids = np.ones((len(packed), n), dtype=np.int32)
        valid = np.zeros(ids.shape, dtype=bool)
        for j, (row, offsets) in enumerate(packed):
            ids[j, : len(row)] = row
            valid[j, : len(row)] = [b > a for a, b in offsets]
        z = self.model(ids, ids != 1)
        return z.transpose(1, 2).masked_fill(~torch.from_numpy(valid[:, None, :]), -1e4)

    @torch.inference_mode()
    def score(self, keys):
        inputs = list(dict.fromkeys((t, q) for t, q, a in keys))
        ix = {k: i for i, k in enumerate(inputs)}
        encoded = [pack(self.tok, *k) for k in inputs]
        z = [None] * len(inputs)
        for b in batches(
            sorted(range(len(inputs)), key=lambda i: len(encoded[i][0])), 16
        ):
            values = self.forward([encoded[i] for i in b]).float().cpu()
            values -= values.amax(-1, keepdim=True)
            for i, a in zip(b, values.numpy(), strict=True):
                z[i] = a
        results = []
        for t, q, a in keys:
            i = ix[t, q]
            results.append(
                max(
                    (
                        float(z[i][0, p] + z[i][1, r])
                        for p, r in spans(t, encoded[i][1], a)
                    ),
                    default=-40.0,
                )
            )
        return results

    def grade(self, base, text, pairs, calibration, assignment):
        questions = sorted({q for q, _ in pairs})
        answers = sorted({a for _, a in pairs})
        if len(questions) < 2 or sum(a in text for a in answers) < 2:
            return None
        cross = [(q, a) for q in questions for a in answers]
        inputs = [(text, q, a) for q, a in cross]
        first = dict(zip(cross, base.score(inputs), strict=True))
        visible = {k for k, s in first.items() if s > -39}
        if len({a for q, a in visible}) < 2:
            return None
        prior = _prior(cross, first, calibration)
        shared = _shared(cross, prior)
        if shared:
            table = dict(zip(cross, prior, strict=True))
            previous = [table[k] for k in pairs]
        else:
            previous = _matrix(pairs, first, assignment)
            if sum(math.log1p(math.exp(-abs(s))) for s in previous) <= -math.log(0.75):
                return previous
        second = dict(zip(cross, self.score(inputs), strict=True))
        if visible != {k for k, s in second.items() if s > -39}:
            return previous
        # A passage can legitimately use one answer for more than one question.
        if shared and _shared(cross, _prior(cross, second, calibration)):
            return previous
        return _matrix(pairs, second, self.assignment, accumulate=math.fsum)
