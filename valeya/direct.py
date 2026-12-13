"""Text-only direct scorers sharing the base embedding table."""

import copy
import json
import math
import re
import unicodedata
from pathlib import Path
from safetensors.torch import load_file
import torch
from torch import nn
from torch.nn import functional as F
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from .contrast import CALIBRATION, margins
from .model import BASE, BASE_HASH, REVISION, digest, resolve, validated

DIRECT_VERSIONS = ("v312", "v316", "v321", "v327", "v339", "v356")
PAIR_VERSIONS = DIRECT_VERSIONS[1:]
CLARIFICATION_VERSIONS = DIRECT_VERSIONS[2:]
REVISION_VERSIONS = ("v339", "v356")
ASSIGNMENT_WEIGHTS = "3cf0cb29ac6078a5baef9928ad5f86b6e454799c07a25799a7f059fc598e8d2f"
MAX_TOKENS = 320
MAX_OPTIONS = 8
PENDING = 256
SLOTS = 7
LENGTH = 352
CLARIFICATION_WEIGHTS = (
    "c34de5e50a1545e6358c51e4f6faea6d9750e0328a39a1fbf96ce17062e97edf"
)
PAIR_WEIGHTS = "a81b48b7081fd9db4bd2ec659cea2687ca08fe230164c6ce30150a883b9d65cc"
WEIGHTS = "77d56d0e9acae15c5ce262269461fec4aa510f7a1dd46c56d6aabccb8de7fb2f"


def batches(items, size):
    for i in range(0, len(items), size):
        yield items[i : i + size]


def trim_menu_options(options, budget):
    """Apply the largest common token limit that leaves room for every option."""
    lower, upper = 1, max(map(len, options))
    while lower < upper:
        cap = (lower + upper + 1) // 2
        if sum(min(cap, len(option)) for option in options) <= budget:
            lower = cap
        else:
            upper = cap - 1
    return [option[:lower] for option in options]


def pack_menu(tokenizer, text, q, *, with_offsets=False, compact_overflow=False):
    contents = [
        o["label"] + " — " + o["description"]
        if o["description"] and o["description"] != o["label"]
        else o["label"]
        for o in q["options"]
    ]
    tokens = tokenizer(
        [text, q["question"], *contents],
        add_special_tokens=False,
        verbose=False,
        return_offsets_mapping=with_offsets,
    )
    passage, question, *options = tokens["input_ids"]
    reserved = len(question) + sum(len(o) + 1 for o in options) + 3
    if not all(options):
        return None
    if reserved > MAX_TOKENS - 32:
        if not compact_overflow or not 2 <= len(options) <= MAX_OPTIONS:
            return None
        question = question[:64]
        option_budget = MAX_TOKENS - 96 - len(question) - len(options) - 3
        options = trim_menu_options(options, option_budget)
        reserved = len(question) + sum(len(o) + 1 for o in options) + 3
    end = tokenizer.eos_token_id
    ids = [
        tokenizer.bos_token_id,
        *passage[: MAX_TOKENS - reserved],
        end,
        end,
        *question,
    ]
    slots = []
    for option in options:
        ids.extend((end, *option))
        slots.append(len(ids) - 1)
    item = (ids, slots, min(len(passage), MAX_TOKENS - reserved))
    return (
        (item, tokens["offset_mapping"][0][: MAX_TOKENS - reserved])
        if with_offsets
        else item
    )


def menu_tensors(ready, pad, device):
    width = max(len(ids) for ids, _, _ in ready)
    batch = len(ready)
    tokens = torch.full((batch, width), pad, dtype=torch.long)
    mask = torch.zeros((batch, width), dtype=torch.long)
    slots = torch.zeros((batch, MAX_OPTIONS), dtype=torch.long)
    valid = torch.zeros((batch, MAX_OPTIONS), dtype=torch.bool)
    passage = torch.zeros((batch, width), dtype=torch.bool)
    for i, (ids, marks, length) in enumerate(ready):
        tokens[i, : len(ids)] = torch.tensor(ids)
        mask[i, : len(ids)] = 1
        slots[i, : len(marks)] = torch.tensor(marks)
        valid[i, : len(marks)] = True
        passage[i, 1 : length + 1] = True
    return tuple(t.to(device) for t in (tokens, mask, slots, valid, passage))


def locate(text, label):
    if not label.strip():
        return []
    return [m.span() for m in re.finditer(re.escape(label.strip()), text, re.I)]


def route(row):
    return (
        row["config"]["selection_mode"] == "multiple"
        and sum(bool(locate(row["text"], o["label"])) for o in row["choices"]) >= 2
    )


def prepare(tok, row):
    q = dict(question=row["question"], options=row["choices"])
    (tokens, ends, n), offsets = pack_menu(
        tok, row["text"], q, compact_overflow=True, with_offsets=True
    )
    ix = []
    attrs = []
    for o, end in zip(row["choices"], ends, strict=True):
        occurrences = locate(row["text"], o["label"])
        spans = []
        for a, b in occurrences:
            if offsets and b <= offsets[-1][1]:
                matched = [j for j, (i, k) in enumerate(offsets, 1) if k > a and i < b]
                if matched:
                    spans.append((min(matched), max(matched)))
        if spans:
            l, r = spans[-1]
            ix.append(
                [
                    end,
                    r,
                    max(l - 1, 1),
                    min(r + 1, n),
                    max(1, l - 2),
                    min(r + 2, n),
                    spans[0][1],
                ]
            )
            attrs.append(
                [
                    1.0,
                    min(len(spans), 4) * 0.25,
                    l / n,
                    spans[0][0] / n,
                    (r - spans[0][0]) / n,
                ]
            )
        else:
            ix.append([end] * SLOTS)
            attrs.append([0.0] * 5)
    return tokens, ix, attrs


def mention_tensors(batch, pad, device):
    n = len(batch)
    w = (max(len(x[0]) for x in batch) + 15) // 16 * 16
    ids = torch.full((n, w), pad, dtype=torch.long)
    mask = torch.zeros_like(ids, dtype=torch.bool)
    valid = torch.zeros(n, 8, dtype=torch.bool)
    idx = torch.zeros(n, 8, SLOTS, dtype=torch.long)
    attrs = torch.zeros(n, 8, 5)
    for i, (tokens, ix, features) in enumerate(batch):
        ids[i, : len(tokens)] = torch.tensor(tokens)
        mask[i, : len(tokens)] = True
        idx[i, : len(ix)] = torch.tensor(ix)
        attrs[i, : len(ix)] = torch.tensor(features)
        valid[i, : len(ix)] = True
    return tuple(t.to(device) for t in (ids, mask, idx.flatten(1), attrs, valid))


class Support(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.local = nn.Sequential(
            nn.LayerNorm(width), nn.Linear(width, 64), nn.GELU(), nn.Dropout(0.12)
        )
        self.mix = nn.Sequential(
            nn.Linear(64 * SLOTS + 5, 144),
            nn.LayerNorm(144),
            nn.GELU(),
            nn.Dropout(0.10),
        )
        self.vote = nn.Sequential(nn.Linear(144 * 3, 72), nn.GELU(), nn.Linear(72, 3))
        self.count = nn.Sequential(
            nn.Linear(144 * 2 + 7, 96), nn.GELU(), nn.Linear(96, 10)
        )
        codes = torch.arange(PENDING)
        bits = (codes[:, None] >> torch.arange(8)) & 1
        self.register_buffer("codes", codes)
        self.register_buffer("bits", bits.float())
        self.register_buffer("sizes", bits.sum(1))

    def forward(self, h, attr, mask):
        x = self.local(h).reshape(len(h), 8, -1)
        x = self.mix(torch.cat([x, attr], 2))
        n = mask.sum(1, keepdim=True)
        avg = (x * mask[:, :, None]).sum(1) / n
        peak = x.masked_fill(~mask[:, :, None], -100.0).amax(1)
        state = self.vote(torch.cat([x, x - avg[:, None], x * peak[:, None]], 2))
        support = state[:, :, 1] - state[:, :, 0]
        p = state.softmax(2)
        summary = torch.cat(
            [
                avg,
                peak,
                (p * mask[:, :, None]).sum(1),
                (p * mask[:, :, None]).amax(1),
                n / 5,
            ],
            1,
        )
        cardinality = self.count(summary)
        z = support @ self.bits.T + cardinality[:, :-1][:, self.sizes]
        z = z.masked_fill(self.codes[None, :] >= (1 << n), -1e4)
        # Independent pending gate also sees the most uncertain option.
        pending = (state[:, :, 2] - state[:, :, :2].logsumexp(2)).masked_fill(
            ~mask, -1e4
        )
        gate = cardinality[:, -1:] + pending.amax(1, keepdim=True)
        z = F.log_softmax(z, 1) + F.logsigmoid(-gate)
        return torch.cat([z, F.logsigmoid(gate)], 1), state


def clean(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def parse(r):
    if r["config"]["selection_mode"] != "multiple" or not 2 <= len(r["choices"]) <= 8:
        return None
    parts = []
    for o in r["choices"]:
        fields = o["label"].split("→")
        if len(fields) != 2 or not all(f.strip() for f in fields):
            return None
        q, a = map(clean, fields)
        if (
            len(q) < 5
            or len(q) > 400
            or len(a) > 200
            or not any(c in q for c in "?？؟")
        ):
            return None
        parts.append((q, a))
    return parts


def pack(tok, text, q):
    pair = tok(
        q,
        text,
        truncation="only_second",
        max_length=LENGTH,
        return_offsets_mapping=True,
        return_attention_mask=False,
    )
    offsets = [
        o if k == 1 else (0, 0)
        for o, k in zip(pair["offset_mapping"], pair.sequence_ids())
    ]
    return pair["input_ids"], offsets


def spans(text, offsets, answer):
    start = 0
    while True:
        pos = text.find(answer, start)
        if pos < 0:
            return
        end = pos + len(answer)
        start = pos + 1
        matches = [
            i for i, (a, b) in enumerate(offsets) if b > pos and a < end and b > a
        ]
        if matches and offsets[matches[0]][0] <= pos and offsets[matches[-1]][1] >= end:
            yield matches[0], matches[-1]


def single_candidates(row):
    """Only attempt extractive scoring when at least one option occurs in the text."""
    if row["config"]["selection_mode"] != "single":
        return []
    text = clean(row["text"])
    options = []
    for i, opt in enumerate(row["choices"]):
        label = clean(opt["label"])
        if not 2 <= len(label) <= 120 or not any(c.isalnum() for c in label):
            continue
        pattern = re.escape(label)
        if label.isascii():
            if label[0].isalnum():
                pattern = r"(?<!\w)" + pattern
            if label[-1].isalnum():
                pattern += r"(?!\w)"
        if re.search(pattern, text):
            options.append((i, label))
    return options


def select_span(row, options, scores, cutoff):
    ranked = sorted(zip(scores, options, strict=True), reverse=True)
    if not ranked or ranked[0][0] < cutoff:
        return None
    if len(ranked) > 1 and ranked[0][0] - ranked[1][0] < 1.0:
        return None
    value, (index, _) = ranked[0]
    return dict(
        status="selected",
        selected_ids=[row["choices"][index]["id"]],
        reader="single_span",
        span_score=value,
    )


class SpanReader:
    def __init__(self, enc, tok, out, device):
        self.enc = enc
        self.tok = tok
        self.out = out
        self.device = device
        self.drop = nn.Identity()

    def forward(self, packed):
        n = 32 * math.ceil(max(len(ids) for ids, _ in packed) / 32)
        ids = torch.tensor(
            [s + [self.tok.pad_token_id] * (n - len(s)) for s, _ in packed],
            device=self.device,
        )
        usable = torch.tensor(
            [[b > a for a, b in off] + [False] * (n - len(off)) for _, off in packed],
            device=self.device,
        )
        x = self.enc(
            input_ids=ids, attention_mask=ids.ne(self.tok.pad_token_id).long()
        ).last_hidden_state
        z = self.out(self.drop(x)).transpose(1, 2)
        return z.masked_fill(~usable[:, None], -1e4)

    @torch.no_grad()
    def score(self, keys):
        self.drop.eval()
        self.enc.eval()
        inputs = list(dict.fromkeys((t, q) for t, q, a in keys))
        ix = {k: i for i, k in enumerate(inputs)}
        packed = [pack(self.tok, *k) for k in inputs]
        scores = []
        for chunk in batches(packed, 24):
            z = self.forward(chunk).float().cpu()
            z = z - z.amax(-1, keepdim=True)
            scores.extend(z.numpy())
        values = []
        for t, q, a in keys:
            j = ix[t, q]
            s = scores[j]
            values.append(
                max(
                    (
                        float(s[0, left] + s[1, right])
                        for left, right in spans(t, packed[j][1], a)
                    ),
                    default=-40.0,
                )
            )
        return values


def menu_scores(reader, rows):
    allkeys = [[(clean(r["text"]), q, a) for q, a in parse(r)] for r in rows]
    unique = list(dict.fromkeys(k for group in allkeys for k in group))
    scored = dict(zip(unique, reader.score(unique), strict=True))
    return [[scored[k] for k in group] for group in allkeys]


def distribution(scores, cutoff):
    odds = [(s - cutoff) * 0.5 + 1.0e-6 for s in scores]
    energies = [
        sum(w for j, w in enumerate(odds) if k >> j & 1)
        for k in range(1 << len(scores))
    ]
    return torch.tensor(
        energies + [-1e4] * (PENDING + 1 - len(energies)), dtype=torch.float32
    )


class MenuHead(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.LayerNorm(width), nn.Linear(width, 80), nn.GELU()
        )
        self.option = nn.Sequential(nn.Linear(240, 64), nn.GELU(), nn.Linear(64, 1))
        self.clarify = nn.Sequential(nn.Linear(160, 64), nn.GELU(), nn.Linear(64, 1))
        self.cardinality = nn.Sequential(
            nn.Linear(160, 48), nn.GELU(), nn.Linear(48, 9)
        )
        codes = torch.arange(PENDING)
        bits = (codes[:, None] >> torch.arange(8)) & 1
        self.register_buffer("codes", codes, persistent=False)
        self.register_buffer("bits", bits.float(), persistent=False)
        self.register_buffer("sizes", bits.sum(1), persistent=False)

    def forward(self, items, valid):
        widths = valid.sum(1)
        z = self.encoder(items)
        mean = (z * valid.unsqueeze(-1)).sum(1) / widths.unsqueeze(1)
        peak = z.masked_fill(~valid.unsqueeze(-1), -100.0).amax(dim=1)
        global_features = torch.cat((mean, peak), -1)
        interaction = torch.cat(
            (z, mean.unsqueeze(1).expand_as(z), z * peak.unsqueeze(1)), -1
        )
        totals = self.option(interaction).squeeze(-1) @ self.bits.T
        legal = self.codes[None, :] < (1 << widths[:, None])
        totals = totals.masked_fill(~legal, -1e4)
        counts = torch.arange(9, device=items.device)
        cardinality = self.cardinality(global_features).masked_fill(
            counts[None, :] > widths[:, None], -1e4
        )
        grouped = totals[:, None, :].masked_fill(
            self.sizes[None, None, :] != counts[None, :, None], -1e4
        )
        within = totals - grouped.logsumexp(-1)[:, self.sizes]
        conditional = (
            within + F.log_softmax(cardinality, 1)[:, self.sizes]
        ).masked_fill(~legal, -1e4)
        pending = self.clarify(global_features)
        return torch.cat(
            (conditional + F.logsigmoid(-pending), F.logsigmoid(pending)), 1
        )


def decode(row, scores):
    cfg = row["config"]
    ids = [o["id"] for o in row["choices"]]
    legal = [
        k
        for k in range(1, 1 << len(ids))
        if cfg["selection_mode"] == "multiple" or k.bit_count() == 1
    ]
    if cfg.get("none_of_the_above"):
        legal.append(0)
    if cfg.get("ask_clarification"):
        legal.append(PENDING)
    p = torch.zeros_like(scores)
    p[legal] = scores[legal].softmax(-1)
    if not torch.isfinite(p).all():
        raise ValueError("Invalid posterior")
    code = int(p.argmax())
    picks = [key for j, key in enumerate(ids) if code >> j & 1]
    return dict(
        **resolve(cfg, picks, code == PENDING),
        probability=float(p[code]),
        none_probability=float(p[0]),
        clarify_probability=float(p[PENDING]),
    )


def inputs(case):
    src, questions = validated(case, allow_single=True)
    rows = []
    for q in questions:
        if not isinstance(q.get("question"), str) or not q["question"].strip():
            raise ValueError("Missing question")
        if not all(
            isinstance(o.get("label"), str)
            and o["label"].strip()
            and isinstance(o["description"], str)
            for o in q["options"]
        ):
            raise ValueError("Supply option labels and optional text descriptions")
        choices = sorted(
            q["options"],
            key=lambda o: (o["label"].casefold(), o["description"].casefold(), o["id"]),
        )
        rows.append(
            dict(
                choices=choices,
                config=q["config"],
                qid=q["id"],
                text=src["text"],
                question=q["question"],
            )
        )
    return rows


# Pinned independently of untrusted bundle metadata.
V327_WEIGHTS = WEIGHTS
V327_READER = "r310"
V327_TEMPERATURE = 2.2
V339_TEMPERATURE = 3.35
REVISION_WEIGHTS = "caa2d3725e475b50f9fca346ac1779b2922408357d121cb39de7029200ea9df6"


def revisable(rows, scores):
    """A second head may revise concrete sets, including sets exceeding a cap."""
    if scores.shape != (len(rows), PENDING + 1):
        raise ValueError("Expected one distribution per named menu")
    output = []
    for row, values in zip(rows, scores, strict=True):
        cfg = row["config"]
        if cfg["selection_mode"] != "multiple":
            raise ValueError("Revision requires a multiple-choice menu")
        best = values[1 : 1 << len(row["choices"])].max().item()
        # Break ties in the order of the complete set codes, as in decode().
        output.append(
            (not cfg.get("none_of_the_above") or best > values[0].item())
            and (not cfg.get("ask_clarification") or best >= values[PENDING].item())
        )
    return output


def assignment_settings(bundle, meta):
    if meta["version"] != "v356":
        return None
    path = bundle / "assignment.safetensors"
    if (
        meta.get("assignment_policy") != "shared-answer-v1"
        or meta.get("assignment_features") != 19
        or meta.get("assignment_tensors") != 2
        or meta.get("assignment_sha256") != ASSIGNMENT_WEIGHTS
        or not path.is_file()
        or digest(path) != ASSIGNMENT_WEIGHTS
    ):
        raise ValueError("v356 assignment weights or policy mismatch")
    learned = load_file(str(path))
    return tuple(learned["coefficients"].tolist()), learned["intercept"].item()


def mentions_settings(meta):
    if meta["version"] in REVISION_VERSIONS:
        if (
            meta.get("mentions_checkpoint") != "r310+r336-head"
            or meta.get("mentions_temperature") != V339_TEMPERATURE
            or meta.get("revision_policy") != "protect_both"
            or meta.get("revision_sha256") != REVISION_WEIGHTS
            or meta.get("revision_tensors") != 19
        ):
            raise ValueError(f"{meta['version']} revision settings mismatch")
        return WEIGHTS, V339_TEMPERATURE
    if meta["version"] != "v327":
        return WEIGHTS, 1.0
    if (
        meta.get("mentions_checkpoint") != V327_READER
        or meta.get("mentions_temperature") != V327_TEMPERATURE
        or type(meta["mentions_temperature"]) not in (float, int)
    ):
        raise ValueError("v327 confidence parameters do not match the released reader")
    return V327_WEIGHTS, V327_TEMPERATURE


class DirectModel:
    """Score supplied options with the readers and calibration pinned to the bundle."""

    def __init__(self, bundle, *, base_dir=None, device="auto"):
        bundle = Path(bundle)
        meta = json.loads((bundle / "manifest.json").read_bytes())
        fp = bundle / "valeya.safetensors"
        expected, self.mentions_temperature = mentions_settings(meta)
        if (
            meta["version"] not in DIRECT_VERSIONS
            or (
                meta["base_model"],
                meta["base_revision"],
                meta["base_sha256"],
                meta["weights_sha256"],
                meta["span_threshold"],
            )
            != (BASE, REVISION, BASE_HASH, expected, -2.25)
            or digest(fp) != expected
        ):
            raise ValueError("Direct manifest or weight mismatch")
        self.assignment = assignment_settings(bundle, meta)
        self.calibration = CALIBRATION
        if meta["version"] in PAIR_VERSIONS:
            pair_file = bundle / "pair.safetensors"
            if (
                meta.get("pair_weights_sha256") != PAIR_WEIGHTS
                or digest(pair_file) != PAIR_WEIGHTS
                or meta.get("default_pair_contrast") is not True
                or meta.get("default_single_evidence") is not False
            ):
                raise ValueError("V316 calibration mismatch")
            delta = load_file(str(pair_file))
            self.calibration = (
                tuple(delta["coef"].tolist()),
                delta["bias"].item(),
                delta["threshold"].item(),
            )
        if meta["version"] in CLARIFICATION_VERSIONS:
            extra = bundle / "clarification.safetensors"
            if (
                meta.get("clarification_sha256") != CLARIFICATION_WEIGHTS
                or meta.get("default_clarification_fallback") is not False
                or meta.get("clarification_tensors") != 49
                or digest(extra) != CLARIFICATION_WEIGHTS
            ):
                raise ValueError(f"{meta['version']} clarification weights mismatch")
        use_mlx = device == "mlx"
        if use_mlx:
            try:
                from .mlx_encoder import install
            except ImportError as exc:
                raise ImportError(
                    "The optional MLX backend requires Apple silicon and pip install '.[mlx]'"
                ) from exc
            device = "cpu"
        if base_dir is None:
            from huggingface_hub import snapshot_download

            base_dir = snapshot_download(
                BASE,
                revision=REVISION,
                allow_patterns=["*.json", "model.safetensors", "*.model"],
            )
        if digest(Path(base_dir) / "model.safetensors") != BASE_HASH:
            raise ValueError("Unexpected base weights")
        if device == "auto":
            device = (
                "cuda"
                if torch.cuda.is_available()
                else "mps"
                if torch.backends.mps.is_available()
                else "cpu"
            )
        self.device = torch.device(device)
        self.version = meta["version"]
        self.cutoff = meta["span_threshold"]
        self.tok = AutoTokenizer.from_pretrained(str(base_dir), local_files_only=True)
        if not self.tok.is_fast:
            raise ValueError("Token offsets require the fast tokenizer")
        enc = (
            AutoModelForSequenceClassification.from_pretrained(
                str(base_dir), local_files_only=True, use_safetensors=True
            )
            .roberta.eval()
            .to(device)
        )
        delta = load_file(str(fp))

        def restore(module, prefix, weights=delta):
            module.load_state_dict(
                {
                    k[len(prefix) :]: v
                    for k, v in weights.items()
                    if k.startswith(prefix)
                },
                strict=True,
            )
            return module.eval().to(device)

        # Span scoring changes layers 1–5, the other two readers share layers 0–3.
        def branch(start):
            shared = [enc.embeddings, *enc.encoder.layer[:start]]
            return copy.deepcopy(enc, {id(x): x for x in shared})

        span = branch(1)
        restore(span.encoder.layer[1:], "span.body.")
        self.span = SpanReader(
            span, self.tok, restore(nn.Linear(384, 2), "span.head."), device
        )
        restore(enc.encoder.layer[3], "shared.")
        self.mentions = branch(4)
        restore(self.mentions.encoder.layer[-2:], "mentions.body.")
        self.support = restore(Support(384), "mentions.head.")
        self.revision = None
        if self.version in REVISION_VERSIONS:
            second = bundle / "revision.safetensors"
            if digest(second) != REVISION_WEIGHTS:
                raise ValueError(f"{self.version} revision weights mismatch")
            self.revision = restore(Support(384), "", load_file(str(second)))
        if self.version in CLARIFICATION_VERSIONS:
            from .clarification import OutcomeHead

            weights = load_file(str(extra))
            self.clarification_encoder = branch(4)
            restore(self.clarification_encoder.encoder.layer[-2:], "body.", weights)
            self.clarification_head = restore(OutcomeHead(), "head.", weights)
        self.enc = enc
        restore(self.enc.encoder.layer[-2:], "menu.body.")
        self.menu = restore(MenuHead(384), "menu.head.")
        if use_mlx:
            install(self)

    def packed(self, rows, mentioned):
        if mentioned:
            ids, mask, idx, attr, valid = mention_tensors(
                [prepare(self.tok, r) for r in rows], self.tok.pad_token_id, self.device
            )
            encoder = self.mentions
        else:
            packed = [
                pack_menu(
                    self.tok,
                    r["text"],
                    dict(question=r["question"], options=r["choices"]),
                    compact_overflow=True,
                )
                for r in rows
            ]
            if any(p is None for p in packed):
                raise ValueError("Invalid menu tokens")
            ids, mask, idx, valid, _ = menu_tensors(
                packed, self.tok.pad_token_id, self.device
            )
            encoder = self.enc
        h = encoder(input_ids=ids, attention_mask=mask).last_hidden_state
        v = h.gather(1, idx[:, :, None].expand(-1, -1, h.shape[-1]))
        if not mentioned:
            return self.menu(v, valid).float().cpu()
        scores = self.support(v, attr, valid)[0].float().cpu()
        if self.revision is not None:
            revise = revisable(rows, scores)
            if any(revise):
                # Reuse encoded features. A mixed batch keeps its original shape.
                updated = self.revision(v, attr, valid)[0].float().cpu()
                if all(revise):
                    return updated
                return torch.where(torch.tensor(revise)[:, None], updated, scores)
        return scores

    @torch.inference_mode()
    def predict(
        self,
        case,
        *,
        single_evidence=False,
        pair_contrast=None,
        clarification_fallback=False,
    ):
        return self._predict_rows(
            inputs(case), single_evidence=single_evidence,
            pair_contrast=pair_contrast, clarification_fallback=clarification_fallback,
        )

    @torch.inference_mode()
    def predict_many(
        self,
        cases,
        *,
        batch_size=8,
        single_evidence=False,
        pair_contrast=None,
        clarification_fallback=False,
    ):
        """Return ordinary responses in request order. Batch size counts questions."""
        from .batch import predict_many

        return predict_many(
            self, cases, batch_size, single_evidence=single_evidence,
            pair_contrast=pair_contrast, clarification_fallback=clarification_fallback,
        )

    def _predict_rows(
        self, rows, *, single_evidence, pair_contrast, clarification_fallback,
        batch_spans=False,
    ):
        if pair_contrast is None:
            pair_contrast = self.version in PAIR_VERSIONS
        groups = {"menu": [], "mentions": [], "span": []}
        results = {}
        if clarification_fallback:
            if self.version not in CLARIFICATION_VERSIONS:
                raise ValueError("Clarification fallback requires v321, v327, v339 or v356")
            from .clarification import answer

            single_evidence = True
            results = answer(self, rows)
        span = self.span
        if batch_spans and len(rows) > 1:
            from .batch import SpanBatch

            span = SpanBatch(self, rows, results, single_evidence, pair_contrast)
        for r in rows:
            if r["qid"] in results:
                continue
            if pair_contrast and (pairs := parse(r)):
                margin = margins(
                    span, clean(r["text"]), pairs, self.calibration,
                    assignment=self.assignment,
                )
                if margin is not None:
                    z = distribution([2 * m for m in margin], 0.0)
                    results[r["qid"]] = dict(**decode(r, z), reader="pair_contrast")
                    continue
            if single_evidence and (options := single_candidates(r)):
                question = clean(r["question"])
                if (
                    len(self.tok(question, add_special_tokens=False)["input_ids"])
                    <= LENGTH - 16
                ):
                    scores = span.score(
                        [(clean(r["text"]), question, a) for _, a in options]
                    )
                    selected = select_span(r, options, scores, self.cutoff)
                    if selected is not None:
                        results[r["qid"]] = selected
                        continue
            mode = "span" if parse(r) else "mentions" if route(r) else "menu"
            groups[mode].append(r)
        for mode, group in groups.items():
            if not group:
                continue
            if mode == "span":
                scores = [
                    distribution(v, self.cutoff) for v in menu_scores(span, group)
                ]
            else:
                scores = self.packed(group, mode == "mentions")
            if mode == "mentions" and self.mentions_temperature != 1.0:
                scores = scores / self.mentions_temperature
            for r, z in zip(group, scores, strict=True):
                results[r["qid"]] = dict(**decode(r, z), reader=mode)
        result = dict(version=self.version, answers=results)
        if single_evidence:
            result["policy"] = "r313-single-evidence"
        if clarification_fallback:
            result["policy"] = "r321-clarification-fallback"
        if pair_contrast:
            result["pair_policy"] = (
                "r356-assignment" if self.assignment is not None else "r316-contrast"
            )
        return result
