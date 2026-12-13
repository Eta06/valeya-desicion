"""Optional v431 text specialist. Load the v400 bundle and the pinned local 4-bit model."""

import json
from pathlib import Path

import torch

from .dynamic import DynamicModel, MANIFEST_SHA256 as PARENT
from .expert_head import Heads, combine
from .model import digest

MANIFEST_SHA256 = "6a84eaa79b9b0085107efac8209c6620a46ae154a190b33f92acd959bc7c4476"
INSTRUCTION = "Answer the question from the record. Does the proposed option belong in the full correct answer? Reply Yes, No, or Unknown only."


def _check_files(folder, files):
    for name, desc in files.items():
        path = folder / name
        if (
            not path.is_file()
            or path.stat().st_size != desc["bytes"]
            or digest(path) != desc["sha256"]
        ):
            raise ValueError(f"Unexpected v431 input file: {name}")


def verified(bundle):
    root = Path(bundle)
    file = root / "manifest.json"
    if (
        root.is_symlink()
        or file.is_symlink()
        or not file.is_file()
        or digest(file) != MANIFEST_SHA256
    ):
        raise ValueError("Unexpected v431 manifest")
    meta = json.loads(file.read_bytes())
    if meta["parent_sha256"] != PARENT or meta["version"] != "v431":
        raise ValueError("Unexpected v431 parent")
    if set(p.name for p in root.iterdir()) != set(meta["files"]) | {
        "manifest.json"
    } or any(p.is_symlink() for p in root.iterdir()):
        raise ValueError("Invalid v431 archive")
    _check_files(root, meta["files"])
    return meta


def verify_external(path, meta):
    # A Hugging Face snapshot can contain symlinks to its own blob store.
    # Read all required bytes before giving the local directory to the loader.
    folder = Path(path)
    files = meta["expert"]["files"]
    if not folder.is_dir():
        raise ValueError("Supply the local Gemma snapshot")
    allowed = set(files) | {
        "README.md",
        "LICENSE",
        ".gitattributes",
        ".cache",
        "verified.json",
    }
    if {p.name for p in folder.iterdir()} - allowed:
        raise ValueError("Unexpected files in the Gemma snapshot")
    _check_files(folder, files)
    return folder


def eligible(row):
    c = row["config"]
    return (
        c["selection_mode"] == "multiple"
        and c.get("none_of_the_above")
        and c.get("ask_clarification")
    )


def prompts(row, tokenizer):
    ids = []
    for option in row["choices"]:
        obj = {
            "record": row["text"],
            "question": row["question"],
            "candidate": option["label"],
        }
        body = json.dumps(obj, ensure_ascii=False, separators=(",", ":"))
        tokens = tokenizer.apply_chat_template(
            [
                {"role": "system", "content": INSTRUCTION},
                {"role": "user", "content": body},
            ],
            tokenize=True,
            add_generation_prompt=True,
            return_dict=False,
            enable_thinking=False,
        )
        if not tokens or len(tokens) > 1600:
            return None
        ids.append(tokens)
    if len(set(map(tuple, ids))) != len(ids):
        return None
    return ids


def shared_length(tokens):
    for pos, column in enumerate(zip(*tokens)):
        if len(set(column)) != 1:
            return pos
    return min(map(len, tokens)) - 1


def _fork(cache, n, mx):
    from copy import copy
    from mlx_lm.models.cache import KVCache, RotatingKVCache

    result = []
    for entry in cache:
        if type(entry) not in (KVCache, RotatingKVCache):
            raise ValueError("Unsupported Gemma cache")
        branch = copy(entry)
        keys, values, *rest = entry.state
        branch.state = (mx.repeat(keys, n, axis=0), mx.repeat(values, n, axis=0), *rest)
        result.append(branch)
    return result


class LocalGemma:
    """Read the final hidden vector for each option without decoding any tokens."""

    def __init__(self, folder, heads):
        from mlx_lm import load

        self.model, self.tokenizer = load(
            str(folder),
            tokenizer_config={"trust_remote_code": False, "local_files_only": True},
        )
        self.model.eval()
        self.encoder = getattr(self.model, "language_model", self.model).model
        self.heads = heads

    def __call__(self, row):
        import mlx.core as mx
        from mlx_lm.models.cache import make_prompt_cache
        import numpy as np

        menus = prompts(row, self.tokenizer)
        if menus is None:
            return None
        n = len(menus)
        prefix = shared_length(menus)
        cache = None
        if prefix:
            common = make_prompt_cache(self.model)
            self.encoder(mx.array([menus[0][:prefix]]), cache=common)
            cache = _fork(common, n, mx)
        tails = [q[prefix:] for q in menus]
        width = max(map(len, tails))
        tokens = mx.array(
            [q + [self.tokenizer.pad_token_id] * (width - len(q)) for q in tails]
        )
        ends = mx.array([len(q) - 1 for q in tails])
        out = self.encoder(tokens, cache=cache)[mx.arange(n), ends]
        mx.eval(out)
        return self.heads.one(np.array(out.astype(mx.float32)))


class ExpertPool:
    def __init__(self, pro, expert, weights):
        self.pro = pro
        self.expert = expert
        self.weights = torch.tensor(weights, dtype=torch.float32)

    def __call__(self, readers, rows):
        active = []
        extra = []
        for i, row in enumerate(rows):
            if eligible(row):
                scores = self.expert(row)
                if scores is not None:
                    active.append(i)
                    extra.append(scores)
        if not active:
            return self.pro(readers, rows)
        width = torch.tensor([len(rows[i]["choices"]) for i in active])
        result = combine(
            [t[active] for t in readers] + [torch.stack(extra)], width, self.weights
        )
        if len(active) == len(rows):
            return result
        fallback = self.pro(readers, rows).clone()
        fallback[active] = result
        return fallback


class ExpertModel(DynamicModel):
    """Use the Expert profile on supported set questions and v400 Pro elsewhere."""

    version = "v431"

    def __init__(
        self, bundle, *, parent_bundle, gemma_dir, base_dir=None, device="mlx"
    ):
        if device not in ("auto", "mlx"):
            raise ValueError("v431 Expert requires MLX. Use v400 Pro or Flash on CPU.")
        meta = verified(bundle)
        folder = verify_external(gemma_dir, meta)
        heads = Heads(bundle)
        super().__init__(parent_bundle, base_dir=base_dir, device="mlx", profile="pro")
        self.profile = "expert"
        self.core.set_scores = ExpertPool(
            self.core.set_scores, LocalGemma(folder, heads), meta["weights"]
        )
