"""One local score-only pass on an independently prepared Inkling runtime."""

import ctypes as ct
import json
import os
from pathlib import Path
import threading
import numpy as np
import torch
from tokenizers import Tokenizer
from valeya.expert import INSTRUCTION
from valeya.model import digest

TOKENIZER = "7f332727f9a3f093dd452a39cc978e6757627e5dad1b0673aa4e75174f236dd6"
MODEL = "c419c87df0488a849fea6e80ec988887b828c8b69091ebea9b3a5b9554d901f6"
SOURCE = "8238e7dad23e7b23b5bc9aee70a6519f41b2d40ebfc3815842d160b27a3f437e"
LIBRARIES = {
    "libllama.1.dylib": "8852c9b6e5a2a795f9e645420a835800c7846652decaad08988f53624ce4a17f",
    "libggml.1.dylib": "584c41dd68ce78b360f4e979217b1510b4b95624de2374fbec8e8db97d46980d",
    "libggml-cpu.1.dylib": "f31da83539d94c34957eec3604c27d8fd35995535ac04bf629bd6b16b7bd78a9",
    "libggml-metal.1.dylib": "cf2b6f2b60b698bd5a9d7e709857b24d4606525a0c26410058383b1e9c58fb15",
    "libggml-blas.1.dylib": "4b9151acb5060111cb53a78b0e05ae12f713fb2aeb8f7932072ba4818d1e26bc",
    "libggml-rpc.1.dylib": "21fd7cccd50ea60487fabb89ebe2da98bdbcec1b61a2272d0c71879c03e65415",
    "libggml-base.1.dylib": "0f51759555ae79a31a2af5ded1a40742a73ed8eed6c00328220e4cc66056785a",
}
LABELS = [982, 4393, 98647]


def check(folder, load_runtime=True, adapter_sha256=None):
    folder = Path(folder).absolute()

    def require(file, h):
        if file.is_symlink() or not file.is_file() or digest(file) != h:
            raise ValueError(f"Incorrect external runtime file {file.name}")

    if folder.is_symlink() or not folder.is_dir():
        raise ValueError("Supply the local runtime directory")
    require(folder / "tokenizer.json", TOKENIZER)
    if load_runtime:
        build = folder / "local-build.json"
        if build.is_symlink() or not build.is_file():
            raise ValueError("Run the offline setup")
        meta = json.loads(build.read_bytes())
        if (
            meta.get("source") != SOURCE
            or meta.get("gguf") != MODEL
            or meta.get("tokenizer") != TOKENIZER
        ):
            raise ValueError("Unexpected local build")
        if (
            not isinstance(adapter_sha256, str)
            or len(adapter_sha256) != 64
            or meta.get("adapter") != adapter_sha256
            or not all(v in "0123456789abcdef" for v in adapter_sha256)
        ):
            raise ValueError(
                "Supply the adapter SHA-256 printed by your trusted local build"
            )
        require(folder / "adapter.dylib", adapter_sha256)
        libs = folder / "bin"
        if {p.name for p in folder.iterdir()} != {
            "bin",
            "local-build.json",
            "adapter.dylib",
            "tokenizer.json",
            "inkling.gguf",
        }:
            raise ValueError("Unexpected local runtime member")
        if libs.is_symlink() or {p.name for p in libs.iterdir()} != set(LIBRARIES):
            raise ValueError("Invalid library directory")
        for k, h in LIBRARIES.items():
            require(libs / k, h)
        require(folder / "inkling.gguf", MODEL)
    return folder


def tree(seqs):
    if (
        not 2 <= len(seqs) <= 8
        or any(not seq for seq in seqs)
        or len({tuple(s) for s in seqs}) != len(seqs)
    ):
        raise ValueError("Invalid option branches")
    prefix = next(
        (i for i, col in enumerate(zip(*seqs)) if len(set(col)) > 1),
        min(map(len, seqs)) - 1,
    )
    tokens = list(seqs[0][:prefix])
    pos = list(range(prefix))
    owner = [-1] * prefix
    ends = []
    for j, seq in enumerate(seqs):
        tokens.extend(seq[prefix:])
        pos.extend(range(prefix, len(seq)))
        owner.extend([j] * (len(seq) - prefix))
        ends.append(len(tokens) - 1)
    return tokens, pos, owner, ends


class Format:
    def __init__(self, folder):
        self.tokenizer = Tokenizer.from_file(
            str(check(folder, False) / "tokenizer.json")
        )
        self.tokenizer.no_padding()
        self.tokenizer.no_truncation()
        if [self.encode(w) for w in ("No", "Yes", "Unknown")] != [[v] for v in LABELS]:
            raise ValueError("Incorrect answer tokens")

    def encode(self, text):
        return self.tokenizer.encode(text, add_special_tokens=False).ids

    def prompts(self, row):
        views = []
        for choice in row["choices"]:
            content = json.dumps(
                dict(
                    record=row["text"],
                    question=row["question"],
                    candidate=choice["label"],
                ),
                ensure_ascii=False,
                separators=(",", ":"),
            )
            if "<|" in content and "|>" in content:
                return None
            seq = self.encode(
                "<|message_system|><|content_text|>" + INSTRUCTION + "<|end_message|>"
                "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|>"
                "<|message_user|><|content_text|>" + content + "<|end_message|>"
                "<|message_model|><|content_text|>"
            )
            views.append(seq)
        if not 2 <= len(views) <= 8 or len({tuple(s) for s in views}) != len(views):
            return None
        return views if len(tree(views)[0]) <= 2048 else None


class Inkling:
    """Load only trusted local output from tools/prepare_inkling.py. Owns native memory."""

    def __init__(self, folder, *, adapter_sha256):
        if os.getenv("GGML_METAL_BF16_DISABLE") != "1":
            raise ValueError("Set GGML_METAL_BF16_DISABLE=1 before starting Python")
        self._guard = threading.Lock()
        self.calls = 0
        self.skipped = 0
        folder = check(folder, adapter_sha256=adapter_sha256)
        self.layout = Format(folder)
        lib = self.lib = ct.CDLL(str(folder / "adapter.dylib"))
        I = ct.c_int32
        C = ct.c_char_p
        P = ct.c_void_p
        T = np.ctypeslib.ndpointer(dtype=np.int32, flags=("C_CONTIGUOUS", "ALIGNED"))
        F = np.ctypeslib.ndpointer(
            dtype=np.float32, flags=("C_CONTIGUOUS", "ALIGNED", "WRITEABLE")
        )
        for name, args, res in [
            ("start_reader", [C, T, I], P),
            ("test_piece", [P, I, C], I),
            ("read_tokens", [P, I, T, T, T, I, T, I, T, F], I),
            ("stop_reader", [P], None),
        ]:
            op = getattr(lib, name)
            op.argtypes = args
            op.restype = res
        out = np.zeros(4, dtype=np.int32)
        self.ctx = lib.start_reader(os.fsencode(folder / "inkling.gguf"), out, 99)
        if not self.ctx:
            raise ValueError("Model load")
        if out.tolist() != [2304, 200058, 48, 26070]:
            self.close()
            raise ValueError("Unexpected Inkling variant")
        for t, w in [
            (982, "No"),
            (4393, "Yes"),
            (98647, "Unknown"),
            (200004, "<|content_text|>"),
            (200001, "<|message_model|>"),
            (200010, "<|end_message|>"),
        ]:
            if lib.test_piece(self.ctx, t, w.encode()):
                self.close()
                raise ValueError(("Model/tokenizer mismatch", w))

    def close(self):
        with self._guard:
            if self.ctx:
                self.lib.stop_reader(self.ctx)
                self.ctx = None

    def _read(self, seqs, labels):
        tok, pos, own, ends = [np.asarray(x, dtype=np.int32) for x in tree(seqs)]
        y = np.full((len(seqs), len(labels)), np.nan, dtype=np.float32)
        if not self.ctx or len(seqs) > 8 or len(tok) > 2048:
            raise ValueError("Dimensions")
        rc = self.lib.read_tokens(
            self.ctx,
            len(tok),
            tok,
            pos,
            own,
            len(seqs),
            ends,
            len(labels),
            np.asarray(labels, np.int32),
            y,
        )
        if rc or not np.isfinite(y).all():
            raise ValueError(("Read", rc))
        return y

    def __call__(self, row):
        views = self.layout.prompts(row)
        with self._guard:
            if not self.ctx:
                raise RuntimeError("The extra reader is closed")
            if views is None:
                self.skipped += 1
                return None
            scores = self._read(views, LABELS)
            self.calls += 1
        result = torch.zeros(8, 3)
        result[: len(scores)] = torch.from_numpy(scores)
        return result
