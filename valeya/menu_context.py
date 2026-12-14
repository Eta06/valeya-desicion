"""One terminal state per branch once the Gemma layers stop writing KV."""

from copy import copy
import json
from pathlib import Path
import numpy as np
import torch
from valeya.mapped_embeddings import Embedding


def shared(seqs):
    if not seqs or any(not s for s in seqs):
        raise ValueError("Empty branch")
    return next(
        (i for i, col in enumerate(zip(*seqs)) if len(set(col)) > 1),
        min(map(len, seqs)) - 1,
    )


def tree(seqs):
    p = shared(seqs)
    tokens = list(seqs[0][:p])
    branch = [-1] * p
    positions = list(range(p))
    ends = []
    for j, seq in enumerate(seqs):
        tokens.extend(seq[p:])
        branch.extend([j] * (len(seq) - p))
        positions.extend(range(p, len(seq)))
        ends.append(len(tokens) - 1)
    return tokens, positions, branch, ends


def visible(pos, arms, window):

    delta = pos[:, None] - pos[None, :]
    common = arms[None, :] < 0
    prefix = (common | (arms[:, None] == arms[None, :])) & (delta >= 0)
    return {"full_attention": prefix, "sliding_attention": prefix & (delta < window)}


class Positions:
    """Flatten tokens into a batch of single positions, preserving the existing rotary transform."""

    def __init__(self, rope, pos):
        self.rotate = rope
        self.pos = pos

    def __call__(self, x, offset=0):
        b, h, n, d = x.shape
        if b != 1 or n != len(self.pos):
            raise ValueError("Position count")
        a = x.transpose(2, 1, 0, 3)
        return self.rotate(a, offset=self.pos).transpose(2, 1, 0, 3)


def rotary(layer, pos):
    cloned = copy(layer)
    attn = copy(layer.self_attn)
    original = layer.self_attn.rope
    attn.rope = Positions(original, pos)
    cloned.self_attn = attn
    if layer.self_attn is attn or layer.self_attn.rope is not original:
        raise ValueError("Mutated reader")
    return cloned


class Terminal:
    def __init__(self, enc):
        self.enc = enc
        self.total = len(enc.layers)
        self.stop = self.total - enc.config.num_kv_shared_layers
        self.sources = tuple(enc.previous_kvs)
        self.keep = set(self.sources[self.stop :])
        if (
            self.total != enc.config.num_hidden_layers
            or not self.keep
            or max(self.keep) >= self.stop
            or not self.stop > 0
        ):
            raise ValueError("No static KV boundary")
        for j, block in enumerate(enc.layers):
            if block.self_attn.has_kv != (j < self.stop) or (
                j >= self.stop
                and enc.layers[self.sources[j]].layer_type != block.layer_type
            ):
                raise ValueError("Unsupported KV path")

    def begin(self, tokens):
        a = self.enc
        e = a.embed_tokens(tokens)
        h = e * a.embed_scale
        aux = None
        if a.hidden_size_per_layer_input:
            aux = a._project_per_layer_inputs(h, a._get_per_layer_inputs(tokens, e))
        return h, aux

    def packed(self, seqs, *, compact=True):
        import mlx.core as mx

        tok, pos, groups, end = tree(seqs)
        if len(tok) > 2048:
            raise ValueError("Packed context exceeds the mask budget")
        x = mx.array([tok])
        positions = mx.array(pos, dtype=mx.int32)
        ends = mx.array(end)
        masks = visible(positions, mx.array(groups), self.enc.window_size)
        h, aux = self.begin(x)
        saved = {}
        for j, b in enumerate(self.enc.layers):
            if j == self.stop and compact:
                h = h[:, ends, :]
                if aux is not None:
                    aux = aux[:, ends, :, :]
                positions = positions[ends]
                masks = {k: t[ends, :] for k, t in masks.items()}
            layer = rotary(b, positions)
            p = aux[:, :, j] if aux is not None else None
            h, kv, _ = layer(
                h,
                mask=masks[b.layer_type],
                per_layer_input=p,
                shared_kv=saved.get(self.sources[j]),
            )
            if j in self.keep:
                saved[j] = kv
        out = h[0] if compact else h[0, ends]
        return self.enc.norm(out)


def body(r):
    if set(r) != {"text", "question", "options"} or not 2 <= len(r["options"]) <= 8:
        raise ValueError("Blind menu")
    return json.dumps(
        dict(record=r["text"], question=r["question"], options=sorted(r["options"])),
        ensure_ascii=False,
        separators=(",", ":"),
    )


RULE = (
    "Use the record to answer the question. Apply every stated condition and exception to each option. "
    "Respect the final facts, including corrections. Some questions have no matching option. "
    "When the record does not settle the answer, use Unknown. Reply only in the requested format."
)
ANY = "Is the full answer known and does at least one listed option qualify? Answer Yes if so, No if none qualify, Unknown if information is missing."
COUNT = "How many listed options belong in the correct answer? Reply with one digit (0 to 8), or ? for missing information."
SLOT = "Does this option belong in the correct answer? Answer Yes, No or Unknown only. Option: "


def prompts(tokenizer, row):
    labels = row["options"]
    if len(set(labels)) != len(labels):
        raise ValueError("Duplicate menu")
    order = sorted(range(len(labels)), key=labels.__getitem__)
    stem = body(row) + "\n"
    if "<|" in stem:
        raise ValueError("Unsupported user text")
    out = []
    for suffix in [SLOT + labels[i] for i in order] + [ANY, COUNT]:
        ids = tokenizer.apply_chat_template(
            [
                dict(role="system", content=RULE),
                dict(role="user", content=stem + suffix),
            ],
            tokenize=True,
            add_generation_prompt=True,
            return_dict=False,
            enable_thinking=False,
        )
        if not ids:
            raise ValueError("Empty")
        out.append(ids)
    if len(set(map(tuple, out))) != len(out) or len(tree(out)[0]) > 2048:
        raise ValueError(("Branch layout", len(tree(out)[0])))
    return out, order


YESNO = ("No", "Yes", "Unknown")
DIGITS = tuple("012345678?")
EXPECTED = (
    3771,
    10784,
    41387,
    236771,
    236770,
    236778,
    236800,
    236812,
    236810,
    236825,
    236832,
    236828,
    236881,
)


def tied_rows(folder):
    """Materialize thirteen rows of the already verified embedding on the host."""
    from tokenizers import Tokenizer

    folder = Path(folder)
    config = json.loads((folder / "config.json").read_bytes())["text_config"]
    if not config["tie_word_embeddings"] or config["final_logit_softcapping"] != 30:
        raise ValueError("Tied projection required")
    token = Tokenizer.from_file(str(folder / "tokenizer.json"))
    ids = [token.encode(s, add_special_tokens=False).ids for s in YESNO + DIGITS]
    if ids != [[q] for q in EXPECTED]:
        raise ValueError("Incompatible vocabulary")
    embedding = Embedding(folder / "model.safetensors", "embed_tokens", 262144, 2560)

    def unpack(k):
        return (
            torch.from_numpy(embedding.tables[k][list(EXPECTED)].copy())
            .view(torch.bfloat16)
            .float()
            .repeat_interleave(64, -1)
        )

    raw = embedding.tables["weight"][list(EXPECTED)].copy()
    values = ((raw[..., None] >> (4 * np.arange(8, dtype=np.uint32))) & 15).astype(
        np.float32
    )
    w = torch.from_numpy(values.reshape(13, 2560)) * unpack("scales") + unpack("biases")
    if not torch.isfinite(w).all():
        raise ValueError("Invalid decoder output")
    return w[:3].contiguous(), w[3:].contiguous()


def request(row):
    return dict(
        text=row["text"],
        question=row["question"],
        options=[c["label"] for c in row["choices"]],
    )


def logits(h, words, digits):
    """Use the same reduction dimensions for the tied three-answer projection."""
    if h.shape != (10, 2560) or not torch.isfinite(h).all():
        raise ValueError("Invalid menu evidence")
    status = 30 * torch.tanh((h[:9] @ words.T) / 30.0)
    count = 30 * torch.tanh((h[9] @ digits.T) / 30.0)
    return status[8].clone(), count


class Context:
    """Read one complete menu without sampling or feeding answers across branches."""

    def __init__(self, reader, folder):
        self.net = Terminal(reader.encoder)
        self.tokenizer = reader.tokenizer
        self.words, self.digits = tied_rows(folder)
        self.calls = 0
        self.skipped = 0

    def __call__(self, row):
        import mlx.core as mx

        try:
            seq, order = prompts(self.tokenizer, request(row))
        except ValueError:
            self.skipped += 1
            return None
        x = self.net.packed(seq)
        mx.eval(x)
        states = torch.from_numpy(np.asarray(x.astype(mx.float32)).copy())
        if states.shape != (len(order) + 2, 2560):
            raise ValueError("Branch count")
        h = torch.zeros(10, 2560)
        h[order + [8, 9]] = states
        self.calls += 1
        return logits(h, self.words, self.digits)
