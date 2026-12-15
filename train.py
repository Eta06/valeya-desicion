"""Train the independent status classifier using only pinned public materials."""

import argparse
import json
import shutil
import subprocess
import sys
from collections import Counter
from hashlib import sha256
from math import cos, pi
from pathlib import Path
from random import Random
from time import monotonic

import b02_clean as data
import reader
import torch
from reader import MAX_TOKENS as LIMIT
from reader import WIDTH
from safetensors.torch import save_file
from torch.nn import functional as F

STEPSIZE = 32
SEED = 629332
DEVICE = reader.device_name()
ROWS = "c23ee60b4a2bffb56dc5471fb5749ce149925e1e5e1967708a06c78716b9a132"
PROVENANCE = "0b08df44dbf8f64e66a2910b305648aaea235e8b73e30728eabd510cc00b697e"


def wait_power():
    if (
        sys.platform == "darwin"
        and "AC Power"
        not in subprocess.check_output(
            ["/usr/bin/pmset", "-g", "batt"], text=True
        ).splitlines()[0]
    ):
        raise RuntimeError("Connect power before running the full experiment")


def system():
    if shutil.disk_usage(".").free < 6.5 * 2**30:
        raise RuntimeError("Insufficient free space")
    p = 1
    if sys.platform == "darwin":
        p = int(
            subprocess.check_output(
                ["/usr/sbin/sysctl", "-n", "kern.memorystatus_vm_pressure_level"]
            )
        )
    if p != 1:
        raise RuntimeError("High memory pressure")
    return dict(pressure=p)


def labels(items):
    y = torch.tensor([r["code"] for r in items])
    widths = torch.tensor([len(r["choices"]) for r in items])
    legal = torch.arange(257)[None, :] < (1 << widths)[:, None]
    legal[:, 256] = True
    return y, legal, torch.arange(8)[None, :] < widths[:, None]


def cpu_state(module):
    return {k: v.detach().cpu().clone() for k, v in module.state_dict().items()}


def state_hash(state):
    h = sha256()
    for k in sorted(state):
        h.update(k.encode())
        h.update(state[k].contiguous().view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def parameters_delta(first, last):
    delta = {
        k: float(torch.linalg.vector_norm(last[k].float() - v.float()))
        for k, v in first.items()
    }
    if (
        not all(torch.isfinite(torch.tensor(list(delta.values()))))
        or max(delta.values()) == 0
    ):
        raise ValueError("No finite body improvement step")
    return dict(
        before_sha256=state_hash(first),
        after_sha256=state_hash(last),
        l2_by_tensor=delta,
        l2=sum((x * x for x in delta.values())) ** 0.5,
        trainable=sum((v.numel() for v in first.values())),
    )


def batches(ids, n):
    for lo in range(0, len(ids), n):
        yield ids[lo : lo + n]


def safe(inputs):
    return [
        i
        for i, t in enumerate(inputs)
        if len(t[0]) < LIMIT and sum((a[0] for a in t[2])) >= 2
    ]


@torch.no_grad()
def bank(reader, inputs):
    n = len(inputs)
    ordered = sorted(range(n), key=lambda i: len(inputs[i][0]), reverse=True)
    bank = torch.empty(n, 2, 56, WIDTH, dtype=torch.bfloat16)
    attributes = torch.empty(n, 8, 5)
    mask = torch.empty(n, 8, dtype=torch.bool)
    print("RAM MiB", round(bank.nbytes / 2**20), flush=True)
    start = monotonic()
    j = 0
    while j < n:
        batch = min(16, max(1, 3700 // len(inputs[ordered[j]][0])))
        ix = ordered[j : j + batch]
        if j == 0 or j // 256 != (j + len(ix)) // 256:
            wait_power()
            print(
                "encode",
                j,
                n,
                round(monotonic() - start, 1),
                system()["pressure"],
                flush=True,
            )
        h, a, v = reader.features([inputs[i] for i in ix])
        bank[ix] = h.cpu().to(bank.dtype)
        attributes[ix] = a.cpu()
        mask[ix] = v.cpu()
        j += len(ix)
    assert mask.sum() == sum((len(p[1]) for p in inputs))
    print("prefix", round(monotonic() - start, 1))
    return (bank, attributes, mask)


def materialize(cache, ix):
    return tuple((t[ix].to(DEVICE) for t in cache))


def tables(rows):
    y, legal, ok = labels(rows)
    target = torch.full((len(y), 8), -100, dtype=torch.long)
    for i, r in enumerate(rows):
        assert len(r["states"]) == len(r["choices"])
        target[i, : len(r["states"])] = torch.tensor(r["states"])
    assert torch.equal(ok, target != -100)
    assert torch.equal((target == 2).any(1), y == 256)
    assert torch.equal(
        ((target == 1).long() * 2 ** torch.arange(8)).sum(1)[y != 256], y[y != 256]
    )
    assert legal[torch.arange(len(y)), y].all()
    return (y, legal, target)


def loss(z, local, y, states, sizes):
    exact = F.nll_loss(z, y)
    state = F.cross_entropy(local.flatten(0, 1), states.flatten())
    miss = torch.stack((z[:, :256].logsumexp(1), z[:, 256]), 1)
    gate = F.nll_loss(miss, (y == 256).long())
    sizes_match = sizes[None, :] == sizes[y][:, None]
    size = -z.masked_fill(~sizes_match, -10000.0).logsumexp(1).mean()
    return exact + 0.65 * state + 0.25 * size + 0.25 * gate


def rate(i, n):
    u = i / max(n - 1, 1)
    if u < 0.06:
        return 0.1 + 0.9 * u / 0.06
    return 0.15 + 0.85 * (1 + cos(pi * (u - 0.06) / 0.94)) / 2


def metrics(z, y, legal, t):
    logp = (z.float() / t).masked_fill(~legal, -10000.0).log_softmax(1)
    p, chosen = logp.exp().max(1)
    hit = chosen == y
    score = (p - hit.float()).square().mean()
    cells = {"positive": (y > 0) & (y != 256), "empty": y == 0, "ask": y == 256}
    return dict(
        n=len(y),
        exact=int(hit.sum()),
        brier=float(score),
        nll=float(F.nll_loss(logp, y)),
        temperature=t,
        counts={k: [int(hit[v].sum()), int(v.sum())] for k, v in cells.items()},
        chosen=Counter(
            ("ask" if c == 256 else str(c.bit_count()) for c in chosen.tolist())
        ),
    )


def optimize(reader, cache, train, dev, seed, epochs, head_lr, body_lr):
    train_y, train_legal, state = tables(train)
    y, legal, _ = labels(dev)
    split = len(train)
    valid = list(range(split, split + len(dev)))
    rng = Random(seed)
    start = monotonic()

    @torch.no_grad()
    def val():
        reader.head.eval()
        z = torch.cat(
            [
                reader.score(*materialize(cache, ix))[0].cpu()
                for ix in batches(valid, 16)
            ]
        )
        assert torch.isfinite(z).all()
        return (
            z,
            min(
                (metrics(z, y, legal, t / 10) for t in range(6, 31)),
                key=lambda r: r["nll"],
            ),
        )

    before, initial = val()
    print("start", initial, flush=True)
    bd = list(reader.body.parameters())
    hd = list(reader.head.parameters())
    assert (
        all((t.requires_grad for t in bd + hd))
        and sum((x.numel() for x in bd)) == 20975616
    )
    assert (
        sum((x.numel() for x in reader.net.enc.net.parameters() if x.requires_grad))
        == 20975616
    )
    reference = cpu_state(reader.body)
    optimizer = torch.optim.AdamW(
        [dict(params=bd, lr=body_lr), dict(params=hd, lr=head_lr)],
        weight_decay=0.01,
        foreach=False,
    )
    schedule = (len(train) + STEPSIZE - 1) // STEPSIZE * epochs
    sizes = torch.tensor([j.bit_count() for j in range(256)] + [9], device=DEVICE)
    assert train_legal[torch.arange(len(train)), train_y].all()
    history = []
    best = None
    step = 0
    for epoch in range(1, epochs + 1):
        reader.head.train()
        order = list(range(split))
        rng.shuffle(order)
        cost = []
        for ix in batches(order, STEPSIZE):
            if step % 64 == 0:
                wait_power()
                system()
            for pg, lr in zip(optimizer.param_groups, [body_lr, head_lr], strict=True):
                pg["lr"] = lr * rate(step, schedule)
            optimizer.zero_grad(set_to_none=True)
            z, l = reader.score(*materialize(cache, ix))
            value = loss(z, l, train_y[ix].to(DEVICE), state[ix].to(DEVICE), sizes)
            value.backward()
            torch.nn.utils.clip_grad_norm_(
                bd + hd, 1.0, error_if_nonfinite=True, foreach=False
            )
            optimizer.step()
            cost.append(float(value.detach()))
            step += 1
        z, rec = val()
        rec.update(epoch=epoch, loss=sum(cost) / len(cost), steps=step)
        history.append(rec)
        key = (rec["exact"], -rec["nll"])
        if best is None or key > best[0]:
            best = (key, rec, reader.state(), z.clone())
        print(
            "dev",
            epoch,
            step,
            rec["exact"],
            rec["counts"],
            round(rec["nll"], 5),
            rec["temperature"],
            round(monotonic() - start, 1),
            flush=True,
        )
    assert step == schedule
    reader.restore(best[2])
    z, _ = val()
    torch.testing.assert_close(z, best[3], rtol=1e-05, atol=1e-05)
    changes = parameters_delta(reference, cpu_state(reader.body))
    assert min(changes["l2_by_tensor"].values()) > 0
    return (
        dict(
            schedule=dict(
                epochs=epochs,
                head_lr=head_lr,
                body_lr=body_lr,
                steps=step,
                seed=seed,
                batch=STEPSIZE,
            ),
            initial=initial,
            history=history,
            winner=best[1],
            changes=changes,
            head_parameters=sum((v.numel() for v in hd)),
        ),
        dict(old=before, new=z),
    )


def records():
    if not data.ROWS.exists() or not data.SIGN.exists():
        data.main()
    if reader.sha(data.ROWS) != ROWS or reader.sha(data.SIGN) != PROVENANCE:
        raise ValueError("Training input digest check failed")
    info = json.loads(data.SIGN.read_bytes())
    source = Path(data.__file__).resolve().parent
    assert all(reader.sha(source / k) == v for k, v in info["source"].items())
    groups = {"train": [], "dev": []}
    for line in data.ROWS.read_bytes().splitlines():
        r = json.loads(line)
        assert r["code"] == data.code(r["states"])
        opts = r["choices"]
        q = reader.normalize(
            dict(text=r["text"], question=r["question"], options=opts, **r["config"])
        )
        local = [r["states"][int(c["id"])] for c in q["choices"]]
        groups[r["split"]].append(dict(q, code=data.code(local), states=local))
    assert len(groups["train"]) == 6400 and len(groups["dev"]) == 800
    assert len(set(data.norm(r["text"]) for g in groups.values() for r in g)) == 7200
    assert not set(
        data.norm(c["label"]) for r in groups["train"] for c in r["choices"]
    ).intersection(data.norm(c["label"]) for r in groups["dev"] for c in r["choices"])
    return groups["train"], groups["dev"]


def main():
    if not __debug__:
        raise RuntimeError("Keep Python assertions enabled")
    cli = argparse.ArgumentParser(
        description="Reproduce Valeya Set Reader from the original Bilge checkpoint"
    )
    cli.add_argument(
        "--offline",
        action="store_true",
        help="Use previously prepared records and the cached base",
    )
    cli.add_argument("--base-dir", type=Path)
    cli.add_argument("--out", type=Path, default=Path("run-b02"))
    args = cli.parse_args()
    if args.offline and not (data.SIGN.exists() and data.ROWS.exists()):
        raise ValueError("Run b02_clean.py first for an offline fit")
    if args.out.exists() and any(args.out.iterdir()):
        raise ValueError("Choose a fresh output directory")
    start = monotonic()
    wait_power()
    system()
    torch.manual_seed(SEED)
    torch.set_num_threads(2 if DEVICE == "mps" else 6)
    training, development = records()
    model = reader.Reader(args.base_dir, device=DEVICE, offline=args.offline)
    a, b = model.encode(training), model.encode(development)
    ix = safe(a)
    assert len(ix) >= 6300 and len(safe(b)) == len(development)
    selected = [training[j] for j in ix]
    print("independent rows", len(ix), len(b), flush=True)
    hidden = bank(model, [a[j] for j in ix] + b)
    if DEVICE == "mps":
        torch.mps.empty_cache()
    results, logits = optimize(
        model, hidden, selected, development, SEED, 6, 0.0007, 0.000016
    )
    args.out.mkdir(exist_ok=True, parents=True)
    path = args.out / "reader.safetensors"
    save_file(model.state(), str(path))
    details = dict(
        name="Valeya Set Reader B02",
        base=reader.BASE_ID,
        revision=reader.REVISION,
        license="bilge-community-1.0",
        attribution="Built with Bilge - https://bilge.gov.tr/license",
        temperature=results["winner"]["temperature"],
        sha256=reader.sha(path),
    )
    results.update(
        train=len(selected),
        omitted=len(training) - len(ix),
        validation=len(b),
        selected_rows=sha256(data.encode(ix)).hexdigest(),
        training_records=ROWS,
        sources=PROVENANCE,
        model=details,
        versions=dict(torch=str(torch.__version__), device=DEVICE),
        seconds=monotonic() - start,
        scripts={
            p.name: reader.sha(p)
            for p in [
                Path(__file__),
                Path(reader.__file__),
                Path(data.__file__),
                Path(data.origin.__file__),
            ]
        },
    )
    for name, doc in [("model", details), ("training", results)]:
        with (args.out / (name + ".json")).open("x") as dest:
            json.dump(doc, dest, ensure_ascii=False, allow_nan=False, indent=2)
    print(
        "selected",
        results["winner"]["epoch"],
        results["winner"]["exact"],
        round(results["seconds"], 1),
    )


if __name__ == "__main__":
    main()
