"""Valeya Set Reader. Built with Bilge — https://bilge.gov.tr/license

Independent derivative. The base is obtained separately with the user's own
access. Only standard Transformers classes and local tensor data are loaded.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from safetensors.torch import load_file
from torch import nn
from torch.nn import functional as F
from transformers import AutoTokenizer, LlamaModel

HERE = Path(__file__).resolve().parent
BASE_ID = "BILGEM-AI/Bilge-embedding-1B"
REVISION = "fe3d333f21dca7dc28d62bffc9d9a8660f2efd16"
BASE_FILES = {
    "model.safetensors": "897be5643445420ac10cf152b6c812a54519e738225b186cfc45bba8881df27f",
    "config.json": "69b86a7dfbe49d439f60830aedb278ad79ea72b6ac55cbc2e946150b01d60e72",
    "tokenizer.json": "14c464852f93d493f7a0814a28c62f3fecedfcc987ee2e6a3714266fb72cff88",
    "tokenizer_config.json": "0a89d3694375e95e7b00821f66da927df3f91db35403fcad95942b02b4fd2eba",
    "special_tokens_map.json": "22e8f358b8b45aaa5c17069508248f5c3a2196ad208a9112c29cefb4111c636e",
}
MAX_OPTIONS = 8
SLOTS = 7
PENDING = 256
MAX_TOKENS = 768
WIDTH = 2048


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def fetch(base=None, offline=False):
    path = (
        Path(base)
        if base
        else Path(
            snapshot_download(
                BASE_ID,
                revision=REVISION,
                local_files_only=offline,
                allow_patterns=[*BASE_FILES, "LICENSE", "TRADEMARK.md", "NOTICE"],
            )
        )
    )
    for f, expected in BASE_FILES.items():
        if sha(path / f) != expected:
            raise ValueError(f"Unexpected base file: {f}. Use revision {REVISION}.")
    return path


def device_name(requested="auto"):
    if requested != "auto":
        return requested
    return (
        "cuda"
        if torch.cuda.is_available()
        else "mps"
        if torch.backends.mps.is_available()
        else "cpu"
    )


class Encoder:
    def __init__(self, base=None, *, device="auto", offline=False):
        self.device = device_name(device)
        path = fetch(base, offline)
        self.tok = AutoTokenizer.from_pretrained(
            path, local_files_only=True, trust_remote_code=False
        )
        self.pad = (
            self.tok.pad_token_id
            if self.tok.pad_token_id is not None
            else self.tok.eos_token_id
        )
        if not self.tok.is_fast:
            raise ValueError("Offset mapping requires a fast tokenizer")
        low = self.device == "mps" or (
            self.device == "cuda" and torch.cuda.is_bf16_supported()
        )
        net, report = LlamaModel.from_pretrained(
            path,
            dtype=torch.bfloat16 if low else torch.float32,
            local_files_only=True,
            attn_implementation="sdpa",
            use_safetensors=True,
            output_loading_info=True,
        )
        if (
            report["missing_keys"]
            or report["mismatched_keys"]
            or any(not k.startswith("classifier.") for k in report["unexpected_keys"])
        ):
            raise ValueError("Unexpected base architecture")
        for layer in net.layers:
            layer.self_attn.is_causal = False
        self.net = net.eval().requires_grad_(False).to(self.device)

    def forward(self, ids, valid):
        n = valid.shape[1]
        mask = valid[:, None, None, :].expand(-1, 1, n, -1).contiguous()
        return self.net(
            input_ids=ids, attention_mask=mask, use_cache=False
        ).last_hidden_state


class Body:
    def __init__(self, base=None, device="auto", offline=False):
        self.enc = Encoder(base, device=device, offline=offline)
        self.last = self.enc.net.layers[-1]
        self.norm = self.enc.net.norm.float()
        self.last.self_attn.o_proj.float()
        self.last.post_attention_layernorm.float()
        self.last.mlp.float()
        self.body = nn.ModuleDict(
            dict(
                out_proj=self.last.self_attn.o_proj,
                post_norm=self.last.post_attention_layernorm,
                down_proj=self.last.mlp.down_proj,
                final_norm=self.norm,
            )
        )
        self.body.requires_grad_(True)


def gather(x, idx):
    return x.gather(1, idx[:, :, None].expand(-1, -1, x.size(-1)))


def trim_menu_options(options, budget):
    """Apply the largest common token limit that leaves room for every option."""
    lower, upper = (1, max(map(len, options)))
    while lower < upper:
        cap = (lower + upper + 1) // 2
        if sum((min(cap, len(option)) for option in options)) <= budget:
            lower = cap
        else:
            upper = cap - 1
    return [option[:lower] for option in options]


def pack_menu(
    tokenizer,
    text,
    q,
    *,
    with_offsets=False,
    compact_overflow=False,
    max_tokens=MAX_TOKENS,
):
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
    reserved = len(question) + sum((len(o) + 1 for o in options)) + 3
    if not all(options):
        return None
    if reserved > max_tokens - 32:
        if not compact_overflow or not 2 <= len(options) <= MAX_OPTIONS:
            return None
        question = question[:64]
        option_budget = max_tokens - 96 - len(question) - len(options) - 3
        options = trim_menu_options(options, option_budget)
        reserved = len(question) + sum((len(o) + 1 for o in options)) + 3
    end = tokenizer.eos_token_id
    ids = [
        tokenizer.bos_token_id,
        *passage[: max_tokens - reserved],
        end,
        end,
        *question,
    ]
    slots = []
    for option in options:
        ids.extend((end, *option))
        slots.append(len(ids) - 1)
    item = (ids, slots, min(len(passage), max_tokens - reserved))
    return (
        (item, tokens["offset_mapping"][0][: max_tokens - reserved])
        if with_offsets
        else item
    )


def locate(text, label):
    if not label.strip():
        return []
    return [m.span() for m in re.finditer(re.escape(label.strip()), text, re.I)]


def prepare(tok, row, *, max_tokens=MAX_TOKENS):
    q = dict(question=row["question"], options=row["choices"])
    (tokens, ends, n), offsets = pack_menu(
        tok,
        row["text"],
        q,
        compact_overflow=True,
        with_offsets=True,
        max_tokens=max_tokens,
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
    return (tokens, ix, attrs)


def tensors(batch, pad, device):
    n = len(batch)
    w = (max((len(x[0]) for x in batch)) + 15) // 16 * 16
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
    return tuple((t.to(device) for t in (ids, mask, idx.flatten(1), attrs, valid)))


@torch.no_grad()
def capture(net, ids, mask, idx):
    taken = {}

    class Cut(Exception):
        pass

    def residual(_, inputs):
        taken["r"] = gather(inputs[0], idx)

    def attention(_, inputs):
        taken["a"] = gather(inputs[0], idx)
        raise Cut

    hooks = [
        net.last.register_forward_pre_hook(residual),
        net.last.self_attn.o_proj.register_forward_pre_hook(attention),
    ]
    try:
        net.enc.forward(ids, mask)
    except Cut:
        pass
    finally:
        for h in hooks:
            h.remove()
    return torch.stack([taken["r"], taken["a"]], 1)


def finish(net, prefix):
    z = prefix[:, 0].float() + net.last.self_attn.o_proj(prefix[:, 1].float())
    return net.norm(z + net.last.mlp(net.last.post_attention_layernorm(z)))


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
            nn.Dropout(0.1),
        )
        self.vote = nn.Sequential(nn.Linear(144 * 3, 72), nn.GELU(), nn.Linear(72, 3))
        self.count = nn.Sequential(
            nn.Linear(144 * 2 + 7, 96), nn.GELU(), nn.Linear(96, 10)
        )
        codes = torch.arange(PENDING)
        bits = codes[:, None] >> torch.arange(8) & 1
        self.register_buffer("codes", codes)
        self.register_buffer("bits", bits.float())
        self.register_buffer("sizes", bits.sum(1))

    def forward(self, h, attr, mask):
        x = self.local(h).reshape(len(h), 8, -1)
        x = self.mix(torch.cat([x, attr], 2))
        return self.score_vectors(x, mask)

    def score_vectors(self, x, mask):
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
        z = z.masked_fill(self.codes[None, :] >= 1 << n, -10000.0)
        pending = (state[:, :, 2] - state[:, :, :2].logsumexp(2)).masked_fill(
            ~mask, -10000.0
        )
        gate = cardinality[:, -1:] + pending.amax(1, keepdim=True)
        z = F.log_softmax(z, 1) + F.logsigmoid(-gate)
        return (torch.cat([z, F.logsigmoid(gate)], 1), state)


class Reader:
    def __init__(self, base=None, *, offline=False, device="auto"):
        self.net = Body(base, device=device, offline=offline)
        self.body = self.net.body
        self.device = self.net.enc.device
        self.head = Support(WIDTH).to(self.device)
        self.tok = self.net.enc.tok
        self.pad = self.net.enc.pad
        self.head.eval()
        self.body.eval()

    def encode(self, rows):
        return [prepare(self.tok, r, max_tokens=MAX_TOKENS) for r in rows]

    def features(self, encoded):
        ids, mask, slots, a, valid = tensors(encoded, self.pad, self.device)
        return capture(self.net, ids, mask, slots), a, valid

    def score(self, h, a, mask):
        return self.head(finish(self.net, h), a, mask)

    def run(self, rows):
        return self.score(*self.features(self.encode(rows)))[0]

    def state(self):
        return {
            name + "." + k: v.detach().cpu().clone()
            for name, mod in [("body", self.body), ("head", self.head)]
            for k, v in mod.state_dict().items()
        }

    def restore(self, values):
        expected = {
            name + "." + k
            for name, mod in [("body", self.body), ("head", self.head)]
            for k in mod.state_dict()
        }
        if set(values) != expected:
            raise ValueError("Incomplete or incompatible tensors")
        for name, mod in [("body", self.body), ("head", self.head)]:
            mod.load_state_dict(
                {
                    k.removeprefix(name + "."): v
                    for k, v in values.items()
                    if k.startswith(name + ".")
                },
                strict=True,
            )
            mod.eval()


def normalize(request):
    if not isinstance(request, dict) or not all(
        isinstance(request.get(k), str) and request[k].strip()
        for k in ["text", "question"]
    ):
        raise ValueError("text and question must be non-empty strings")
    opts = request.get("options")
    if not isinstance(opts, list) or not 2 <= len(opts) <= MAX_OPTIONS:
        raise ValueError("Supply 2 to 8 candidate names")
    rows = []
    for j, item in enumerate(opts):
        if isinstance(item, str):
            item = {"label": item}
        if not isinstance(item, dict) or set(item) - {"id", "label", "description"}:
            raise ValueError("Unexpected option fields")
        label = item.get("label")
        oid = item.get("id", str(j))
        desc = item.get("description", "")
        if (
            not isinstance(oid, str)
            or not oid.strip()
            or not isinstance(label, str)
            or not label.strip()
            or not isinstance(desc, str)
        ):
            raise ValueError(
                "Each option requires a label, with optional string id and description"
            )
        rows.append(dict(id=oid, label=label.strip(), description=desc))
    if len({x["label"].casefold() for x in rows}) != len(opts) or len(
        {x["id"] for x in rows}
    ) != len(opts):
        raise ValueError("Duplicate labels or ids")
    rows.sort(
        key=lambda c: (c["label"].casefold(), c["description"].casefold(), c["id"])
    )
    cfg = dict(
        selection_mode="multiple",
        max_selections=None,
        ask_clarification=True,
        none_of_the_above=True,
    )
    if set(request) - set(cfg) - {"text", "question", "options"}:
        raise ValueError("Unknown request field")
    for k in cfg:
        if k in request:
            cfg[k] = request[k]
    if cfg["selection_mode"] not in ("multiple", "single"):
        raise ValueError("Invalid selection_mode")
    if not all(
        type(cfg[k]) is bool for k in ("ask_clarification", "none_of_the_above")
    ):
        raise ValueError("Switch values must be boolean")
    cap = cfg["max_selections"]
    if cap is not None and (
        type(cap) is not int
        or not 1 <= cap <= len(rows)
        or cfg["selection_mode"] != "multiple"
    ):
        raise ValueError(
            "max_selections requires multiple mode and a positive limit up to the menu size"
        )
    return dict(
        text=request["text"], question=request["question"], choices=rows, config=cfg
    )


def decode(row, scores):
    if scores.shape != (257,) or not torch.isfinite(scores).all():
        raise ValueError("Invalid decision distribution")
    cfg = row["config"]
    choices = row["choices"]
    legal = [
        i
        for i in range(1, 1 << len(choices))
        if cfg["selection_mode"] == "multiple" or i.bit_count() == 1
    ]
    if cfg["none_of_the_above"]:
        legal.append(0)
    if cfg["ask_clarification"]:
        legal.append(PENDING)
    probs = torch.zeros_like(scores)
    probs[legal] = scores[legal].softmax(0)
    winner = int(probs.argmax())
    ids = [o["id"] for j, o in enumerate(choices) if winner >> j & 1]
    result = dict(
        status="selected",
        selected_ids=ids,
        probability=float(probs[winner]),
        none_probability=float(probs[0]),
        clarify_probability=float(probs[PENDING]),
    )
    if winner == PENDING:
        result.update(status="needs_clarification")
    elif winner == 0:
        result.update(status="none_of_the_above")
    elif cfg["max_selections"] is not None and len(ids) > cfg["max_selections"]:
        result.update(
            status="constraint_conflict", supported_ids_before_cap=ids, selected_ids=[]
        )
    # Marginals are not mutually exclusive probabilities in multiple mode.
    bits = torch.arange(256)[:, None] >> torch.arange(len(choices)) & 1
    support = probs[:256] @ bits.float()
    result["selected_labels"] = [
        c["label"] for c in choices if c["id"] in result["selected_ids"]
    ]
    result["options"] = [
        dict(id=o["id"], label=o["label"], support=float(p))
        for o, p in zip(choices, support, strict=True)
    ]
    return result


class SetReader:
    def __init__(
        self,
        weights=HERE / "reader.safetensors",
        *,
        base=None,
        device="auto",
        offline=False,
    ):
        weights = Path(weights)
        info = json.loads(weights.with_name("model.json").read_bytes())
        if (
            info["base"] != BASE_ID
            or info["revision"] != REVISION
            or sha(weights) != info["sha256"]
        ):
            raise ValueError("Inconsistent adapter and metadata")
        self.temperature = float(info["temperature"])
        if not 0.1 <= self.temperature <= 10:
            raise ValueError("Invalid calibration")
        self.model = Reader(base, device=device, offline=offline)
        self.model.restore(load_file(str(weights), device="cpu"))

    @torch.inference_mode()
    def predict(self, request):
        row = normalize(request)
        full = prepare(self.model.tok, row, max_tokens=1000000000)
        if len(full[0]) > MAX_TOKENS:
            raise ValueError(
                "Input exceeds the 768-token reader window. Shorten text or option descriptions."
            )
        z = (
            self.model.score(*self.model.features([full]))[0].float().cpu()[0]
            / self.temperature
        )
        return decode(row, z)


def main():
    p = argparse.ArgumentParser(description="Valeya Set Reader · Built with Bilge")
    p.add_argument(
        "--base-dir",
        type=Path,
        help="Folder containing the pinned Hugging Face snapshot",
    )
    p.add_argument("--weights", type=Path, default=HERE / "reader.safetensors")
    p.add_argument("--offline", action="store_true")
    p.add_argument("--device", choices=["auto", "cpu", "mps", "cuda"], default="auto")
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--example", action="store_true")
    group.add_argument(
        "--input", type=Path, help="UTF-8 JSON request or list of requests"
    )
    args = p.parse_args()
    if args.device == "cpu" or (args.device == "auto" and device_name() == "cpu"):
        torch.set_num_threads(min(6, torch.get_num_threads()))
    items = json.loads(
        (HERE / "examples.json" if args.example else args.input).read_bytes()
    )
    requests = items if isinstance(items, list) else [items]
    for item in requests:
        normalize(item)
    engine = SetReader(
        args.weights, base=args.base_dir, device=args.device, offline=args.offline
    )
    ans = [engine.predict(x) for x in requests]
    print(
        json.dumps(
            ans if isinstance(items, list) else ans[0], ensure_ascii=False, indent=2
        )
    )


if __name__ == "__main__":
    main()
