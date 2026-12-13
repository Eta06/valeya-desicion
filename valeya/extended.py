"""Optional local v378 runner. The small v356 model is still used for ordinary menus."""

from pathlib import Path
import json
import torch
from .batch import SpanBatch, predict_many
from .direct import DirectModel, inputs, decode, parse, clean, distribution
from .model import digest
from .extended_readers import Documents, Emotions, scope

MANIFEST_SHA256 = "e44abf6fa933a92ffd0b86bea0d291326ad372698bb673bbb79c7ed04125a4c4"


def verified(path):
    file = path / "manifest.json"
    if file.is_symlink() or digest(file) != MANIFEST_SHA256:
        raise ValueError("Unexpected v378 manifest")
    meta = json.loads(file.read_bytes())
    for name, record in meta["files"].items():
        target = path / name
        if (
            target.is_symlink()
            or target.parent.is_symlink()
            or target.stat().st_size != record["bytes"]
            or digest(target) != record["sha256"]
        ):
            raise ValueError(f"Unexpected v378 file: {name}")
    return meta


class EnhancedModel:
    """A text-only decision model with conditional document and emotion readers.

    Load the verified package once. `device='mlx'` uses Apple silicon. Other
    devices use Torch and FP32 arithmetic. The options and their IDs belong
    to the calling application.
    """

    version = "v378"
    core_type = DirectModel

    def __init__(self, bundle, *, base_dir=None, device="auto"):
        root = Path(bundle)
        meta = verified(root)
        self.core = self.core_type(root / "core", base_dir=base_dir, device=device)
        where = "mlx" if device == "mlx" else self.core.device
        self.documents = Documents(root / "doc", meta["document"], where)
        self.emotions = Emotions(root / "affect", meta["affect"], where)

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
            inputs(case),
            single_evidence=single_evidence,
            pair_contrast=pair_contrast,
            clarification_fallback=clarification_fallback,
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
        """Bound the number of questions per batch. Return one result per input request."""
        return predict_many(
            self,
            cases,
            batch_size,
            single_evidence=single_evidence,
            pair_contrast=pair_contrast,
            clarification_fallback=clarification_fallback,
        )

    def _predict_rows(
        self,
        rows,
        *,
        single_evidence,
        pair_contrast,
        clarification_fallback,
        batch_spans=False,
    ):
        ordinary = []
        docs = []
        answers = {}
        joint = {}
        contrast = True if pair_contrast is None else pair_contrast
        for row in rows:
            subset = scope(row)
            if subset is not None:
                text = row["text"]
                if text not in joint:
                    joint[text] = self.emotions.joint(text)
                if joint[text] is not None:
                    p = self.emotions.project(joint[text], subset[1])
                    answers[row["qid"]] = dict(
                        **decode(row, p.clamp(min=1e-25).log()), reader="affect"
                    )
                    continue
            if contrast and (pairs := parse(row)):
                docs.append((row, pairs))
            else:
                ordinary.append(row)

        if docs:
            spans = self.core.span
            if batch_spans and len(docs) > 1:
                spans = SpanBatch(self.core, [r for r, _ in docs], {}, False, True)
            for row, pairs in docs:
                margin = self.documents.grade(
                    spans,
                    clean(row["text"]),
                    pairs,
                    self.core.calibration,
                    self.core.assignment,
                )
                if margin is None:
                    ordinary.append(row)
                else:
                    z = distribution([2 * m for m in margin], 0.0)
                    answers[row["qid"]] = dict(**decode(row, z), reader="pair_contrast")

        if ordinary:
            base = self.core._predict_rows(
                ordinary,
                single_evidence=single_evidence,
                pair_contrast=contrast,
                clarification_fallback=clarification_fallback,
                batch_spans=batch_spans,
            )
            answers.update(base["answers"])
        result = dict(
            version=self.version, answers={r["qid"]: answers[r["qid"]] for r in rows}
        )
        if contrast:
            result["pair_policy"] = "v378-selective"
        if clarification_fallback:
            result["policy"] = "r321-clarification-fallback"
        elif single_evidence:
            result["policy"] = "r313-single-evidence"
        return result
