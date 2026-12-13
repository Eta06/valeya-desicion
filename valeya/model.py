"""Run a pinned MiniLM backbone with a released Valeya decision delta."""
from hashlib import file_digest
import json
from pathlib import Path
import unicodedata

from safetensors.torch import load_file
import torch
from torch import nn
from torch.nn import functional as F
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from .scope import temporal_views, topic_views

BASE = "MoritzLaurer/multilingual-MiniLMv2-L6-mnli-xnli"
REVISION = "0a71e92a985b6e1ad1828cf67ce9c459639c1dca"
BASE_HASH = "91b323ccf247ec1e3b5925d566230bae7c52de8147e6062b42e250089a3fc80b"
STATES = ("excluded", "supported", "unresolved")
MAX_OPTIONS = 8
PENDING = MAX_OPTIONS + 1


def digest(path):
    with Path(path).open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def normalize(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def canonical(questions):
    def option_key(o):
        return normalize(o["label"]), normalize(o["description"]), o["label"], o["description"], o["id"]

    return sorted(
        [{**q, "options": sorted(q["options"], key=option_key)} for q in questions],
        key=lambda q: (normalize(q["question"]), q["question"], tuple(map(option_key, q["options"])), q["id"]),
    )


def resolve(config, picks, pending):
    if pending:
        status = "needs_clarification" if config.get("ask_clarification", False) else "undetermined"
        return {"status": status, "selected_ids": []}
    cap = config.get("max_selections")
    if cap is not None and len(picks) > cap:
        return {"status": "constraint_conflict", "selected_ids": [], "supported_ids_before_cap": picks}
    if picks:
        return {"status": "selected", "selected_ids": picks}
    status = "none_of_the_above" if config.get("none_of_the_above", False) else "undetermined"
    return {"status": status, "selected_ids": []}


def validated(case, *, allow_single=False):
    source = case["input"]
    if any(source.get(key) for key in ("media", "image", "images", "audio", "video")):
        raise ValueError("Published checkpoints accept text inputs.")
    if not isinstance(source.get("text"), str) or not source["text"].strip():
        raise ValueError("input.text must be a nonempty string.")
    questions = case["questions"]
    if not questions or len({q["id"] for q in questions}) != len(questions):
        raise ValueError("Supply questions with distinct IDs.")
    result = []
    for question in questions:
        cfg = question["config"]
        if allow_single and cfg.get("selection_mode") not in ("single", "multiple"):
            raise ValueError("Expected single or multiple selection.")
        if not allow_single and cfg.get("selection_mode") != "multiple":
            raise ValueError("Published checkpoints use selection_mode=multiple. Use a cap of 1 to detect conflicts.")
        if any(cfg.get(flag) for flag in ("additional_option_creator", "double_verify")):
            raise ValueError("This checkpoint only scores the supplied options.")
        options = question["options"]
        if not 2 <= len(options) <= MAX_OPTIONS or len({o["id"] for o in options}) != len(options):
            raise ValueError("Supply 2 to 8 options with distinct IDs.")
        cap = cfg.get("max_selections")
        if cap is not None and (type(cap) is not int or not 1 <= cap <= len(options)):
            raise ValueError("max_selections must be a positive integer within the menu size.")
        result.append({**question, "options": [{"description": "", **o} for o in options]})
    return source, canonical(result)


class CountHead(nn.Module):
    def __init__(self, width, contextual):
        super().__init__()
        self.encode = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 32), nn.GELU()) if contextual else None
        size = 3 * MAX_OPTIONS + 1 + (3 * 32 if contextual else 0)
        self.relate = nn.Sequential(nn.Linear(size, 64), nn.GELU(), nn.Linear(64, 48), nn.GELU())
        self.count = nn.Linear(48, MAX_OPTIONS + 1)
        self.resolution = nn.Linear(48, 1)

    def forward(self, vectors, posterior, widths):
        vectors = torch.stack([F.pad(v, (0, 0, 0, MAX_OPTIONS - len(v))) for v in vectors.split(widths)])
        scores = torch.stack([F.pad(v, (0, 0, 0, MAX_OPTIONS - len(v))) for v in posterior.split(widths)])
        counts = torch.tensor(widths, device=vectors.device)[:, None]
        mask = torch.arange(MAX_OPTIONS, device=vectors.device)[None, :] < counts
        ranked = scores.masked_fill(~mask.unsqueeze(-1), -1.).sort(dim=1, descending=True).values.flatten(1)
        inputs = [ranked, counts.to(vectors.dtype) / MAX_OPTIONS]
        if self.encode is not None:
            encoded, valid = self.encode(vectors), mask.unsqueeze(-1)
            inputs.extend(((encoded * valid).sum(1) / counts,
                           encoded.masked_fill(~valid, -1e4).amax(1),
                           encoded.masked_fill(~valid, 1e4).amin(1)))
        hidden = self.relate(torch.cat(inputs, dim=1))
        allowed = torch.arange(MAX_OPTIONS + 1, device=vectors.device)[None, :] <= counts
        cardinality = self.count(hidden).masked_fill(~allowed, -1e4).log_softmax(dim=1)
        unresolved = self.resolution(hidden)
        return torch.cat((cardinality + F.logsigmoid(-unresolved), F.logsigmoid(unresolved)), dim=1)


class DecisionModel:
    def __init__(self, bundle, *, base_dir=None, device="auto", decoder="context"):
        bundle = Path(bundle)
        m = json.loads((bundle / "manifest.json").read_bytes())
        if (m["base_model"], m["base_revision"], m["base_sha256"]) != (BASE, REVISION, BASE_HASH):
            raise ValueError("This release expects the pinned MiniLM base.")
        weights = bundle / "valeya.safetensors"
        if digest(weights) != m["weights_sha256"]:
            raise ValueError("The release weight checksum does not match.")
        if base_dir is not None and digest(Path(base_dir) / "model.safetensors") != BASE_HASH:
            raise ValueError("The local base weight checksum does not match.")
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
        self.device = torch.device(device)
        self.version = m["version"]
        source = str(base_dir) if base_dir else BASE
        options = {"local_files_only": True} if base_dir else {"revision": REVISION}
        self.tokenizer = AutoTokenizer.from_pretrained(source, **options)
        self.encoder = AutoModelForSequenceClassification.from_pretrained(source, **options)
        state = load_file(str(weights))
        layers = {key: value for key, value in state.items() if key.startswith("roberta.encoder.layer.")}
        expected = {key for key in self.encoder.state_dict()
                    if any(key.startswith(f"roberta.encoder.layer.{i}.") for i in (3, 4, 5))}
        if set(layers) != expected:
            raise ValueError("Unexpected layer keys in the release delta.")
        self.encoder.load_state_dict(layers, strict=False)
        self.encoder.to(self.device).eval()
        width = self.encoder.config.hidden_size + self.encoder.num_labels
        self.readout = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 80), nn.GELU(), nn.Linear(80, 3))
        self.readout.load_state_dict({k.removeprefix("head."): v for k, v in state.items() if k.startswith("head.")})
        self.readout.to(self.device).eval()
        self.count = None
        if m["count_decoders"]:
            if decoder not in m["count_decoders"]:
                raise ValueError(f"Choose a count decoder from {m['count_decoders']}.")
            self.count = CountHead(width, contextual=decoder == "context")
            prefix = f"count.{decoder}."
            self.count.load_state_dict({k.removeprefix(prefix): v for k, v in state.items() if k.startswith(prefix)})
            self.count.to(self.device).eval()

    @torch.inference_mode()
    def predict(self, case):
        source, questions = validated(case)
        text = source["text"]
        topical = topic_views(text, questions)
        temporal = temporal_views(text, questions, source.get("locale", ""))
        prompts = []
        for q, scoped, timed in zip(questions, topical, temporal, strict=True):
            claims = [f"Question (multiple): {q['question']}\nCandidate answer: {o['label']}"
                      + (f" — {o['description']}" if o["description"] and o["description"] != o["label"] else "")
                      for o in q["options"]]
            ids = self.tokenizer([scoped if timed == text else timed] * len(claims), claims,
                                 truncation=True, max_length=224, return_attention_mask=False)["input_ids"]
            prompts.extend(ids)
        chunks = []
        for start in range(0, len(prompts), 16):
            batch = self.tokenizer.pad({"input_ids": prompts[start:start + 16]}, return_tensors="pt").to(self.device)
            hidden = self.encoder.roberta(**batch).last_hidden_state[:, 0]
            classifier = self.encoder.classifier
            logits = classifier.out_proj(classifier.dropout(torch.tanh(classifier.dense(classifier.dropout(hidden)))))
            chunks.append(torch.cat((hidden, logits), dim=1))
        vectors = torch.cat(chunks)
        support = self.readout(vectors).softmax(1)
        widths = [len(q["options"]) for q in questions]
        counts = self.count(vectors, support, widths).argmax(1).tolist() if self.count is not None else [None] * len(questions)
        out = {}
        for q, values, count in zip(questions, support.cpu().split(widths), counts, strict=True):
            ids = [o["id"] for o in q["options"]]
            if count is None:
                states = values.argmax(1).tolist()
                picks = [option for option, state in zip(ids, states, strict=True) if state == 1]
                pending = 2 in states
            else:
                pending = count == PENDING
                selected = set(values[:, 1].argsort(descending=True)[:0 if pending else count].tolist())
                picks = [option for i, option in enumerate(ids) if i in selected]
            out[q["id"]] = {
                **resolve(q["config"], picks, pending),
                "support_scores": dict(zip(ids, values[:, 1].tolist(), strict=True)),
            }
        return {"version": self.version, "answers": out}
