"""Batch across documents, with disjoint question identifiers and batch-local evidence."""

from .direct import LENGTH, inputs, clean, parse, single_candidates


def predict_many(model, cases, batch_size, **policy):
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")
    responses = []
    pending = []

    def flush():
        if not pending:
            return
        rows = [dict(row, qid=i) for i, (_, row) in enumerate(pending)]
        result = model._predict_rows(rows, batch_spans=True, **policy)
        header = {k: v for k, v in result.items() if k != "answers"}
        for key, (request, row) in enumerate(pending):
            target = responses[request]
            target.update(header)
            target["answers"][row["qid"]] = result["answers"][key]
        pending.clear()

    for i, case in enumerate(cases):
        questions = inputs(case)
        responses.append({"answers": {}})
        for row in questions:
            pending.append((i, row))
            if len(pending) == batch_size:
                flush()
    flush()
    return responses


class SpanBatch:
    """Score the needed (source, question, option) triples in one group.

    Evidence never crosses text boundaries. Pair comparisons still use
    only the alternatives offered to that particular question.
    """

    def __init__(self, model, rows, done, single, contrast):
        keys = {}
        for row in rows:
            if row["qid"] in done:
                continue
            pairs = parse(row)
            if pairs:
                text = clean(row["text"])
                if contrast:
                    questions = sorted({q for q, _ in pairs})
                    answers = sorted({a for _, a in pairs})
                    if len(questions) >= 2 and sum(a in text for a in answers) >= 2:
                        pairs = [(q, a) for q in questions for a in answers]
                for q, a in pairs:
                    keys[text, q, a] = None
            elif single and (options := single_candidates(row)):
                q = clean(row["question"])
                if (
                    len(model.tok(q, add_special_tokens=False)["input_ids"])
                    <= LENGTH - 16
                ):
                    text = clean(row["text"])
                    for _, a in options:
                        keys[text, q, a] = None
        self.scores = (
            dict(zip(keys, model.span.score(list(keys)), strict=True)) if keys else {}
        )

    def score(self, keys):
        return [self.scores[key] for key in keys]
