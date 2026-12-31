"""Matched and mixed scenes on separate tiles. Two independent chains."""

from pathlib import Path
import tempfile, sys, json
from concurrent.futures import ProcessPoolExecutor
import torch
import numpy as np
from . import rate_prior as rp
from .rate_sampler import sample, bind, build
from .expanded_study import independent
from .retention_law import OUT


def score(q, y):
    q = np.pad(q, ((0, 0), (0, max(0, int(y.max()) + 1 - q.shape[1]))))
    hit = y > 0
    correct = q[np.arange(len(y)), y]
    tp = correct[hit].sum()
    pred = (1 - q[:, 0]).sum()
    return dict(
        f1=float(2 * tp / max(1e-15, pred + hit.sum())),
        brier=float(np.mean(1 + (q * q).sum(1) - 2 * correct)),
        pred=float(pred),
        tp=float(tp),
        top=int(((q.argmax(1) == y) & hit).sum()),
        recall=float(tp / max(1, hit.sum())),
    )


def assess(fn, law, y, seed):
    a, b = [sample(fn, law, seed + j) for j in (0, 1)]
    return dict(**score((a + b) / 2, y), gap=float(np.mean(((a - b) ** 2).sum(1))))


def geometric(data, p):
    n = len(p)
    line = np.zeros((n, 7))
    line[:, 3] = 1
    # Fixed prior: 1/2 straight and 1/2 uniform on the continuous range.
    fixed = 0.5 * line + 0.5 * rp.BASE / rp.BASE.sum()
    return dict(
        line=rp.motion(data, line),
        fixed=rp.motion(data, fixed),
        adaptive=rp.motion(data, rp.nodes(p)),
    )


def group(args):
    root, k, so, stage = args
    torch.set_num_threads(1)
    fn = bind(so)
    net = rp.restore(rp.prior(), "rate_prior")
    rows = []
    if stage in [2, 3]:
        from .crowd_fit import models

        corrections = models()
        if stage == 3:
            v = corrections["joint"]
            corrections = {
                "motion_only": v[:4] + [0.0] * 4,
                "hit_only": [0.0] * 4 + v[4:],
            }
    for meta, omega, y, data in rp.scenes(root, [k], 4, True):
        p = rp.predict(net, data)
        seed = 140000 + k * 10000 + 100 * meta["n"] + 2 * meta["u"]
        if stage == 1:
            laws = geometric(data, p)
        else:
            from .crowd_fit import correct

            laws = {name: correct(data, p, v) for name, v in corrections.items()}
        results = {name: assess(fn, law, y[:, -1], seed) for name, law in laws.items()}
        if stage == 2:
            for name, law in [
                ("adaptive", rp.motion(data, rp.nodes(p))),
                ("joint", laws["joint"]),
            ]:
                results[name + "_free"] = score(independent(law), y[:, -1])
        turn = 1 - p[:, 0]
        rows.append(
            dict(
                **meta,
                true=int((y[:, -1] > 0).sum()),
                turn=float(turn.mean()),
                turn_brier=float(np.mean((turn - (omega != 0)) ** 2)),
                mae=float(np.mean(abs(rp.nodes(p) @ rp.RATES - omega))),
                scores=results
            )
        )
    print(k, flush=True)
    return rows


def main(root, stage):
    with tempfile.TemporaryDirectory() as folder:
        so = build(folder)
        with ProcessPoolExecutor(max_workers=5) as pool:
            rows = sum(pool.map(group, [(root, k, so, stage) for k in rp.TEST]), [])
    name = {1: "rate_study", 2: "crowd_study", 3: "crowd_parts"}[stage]
    (OUT / (name + ".json")).write_text(json.dumps(rows) + "\n")


if __name__ == "__main__":
    root = Path(sys.argv[1])
    rp.acquire(root)
    main(root, int(sys.argv[2]))
