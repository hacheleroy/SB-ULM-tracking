"""Joint objective and multi-track reconnection on the same detections."""

import numpy as np
import sys, json, tempfile
from pathlib import Path
from . import path_objective as po, exchange_bridge as eb
from .proposal_study import rev, compile_chain, candidates, pl, read


def raw(root, k, solver):
    cfg, dev, test = rev.lr.u.prepare(root, k)
    prior = json.loads((rev.OUT / "bridge_transfer.json").read_text())["long"][str(k)]
    pars = read("adjacent_revision", k)["demo"][1]
    r = cfg["r"]
    net = rev.lr.train(dev, r, False)

    def get(i):
        a, b = dev if i < 0 else test
        sl = slice(None) if i < 0 else slice(128 * i, 128 * i + 128)
        g = rev.build(a[sl], r, net, prior)
        old = candidates(g, pars, solver)
        ids = rev.lr.u.observations(a[sl], b[sl], r, False)[1]
        z = pl.pool(old, a[sl], r)
        z.x = z.x.astype("f")
        return z, old, ids, b[sl]

    return get


def study(get, k, fn, solver):
    frozen = (
        read("adaptive_policy", k),
        read("track_persistence", k)["models"]["adapted"],
    )
    rows = []
    blocks = []
    for i in range(-1, 4):
        data = get(i)
        if i < 0:
            models = po.train(data, solver)
            p = po.predict(data[0], models["joint"]["weights"])
        else:
            row, _, p = po.assess(data, models, solver)
            rows.append(row)
        state = eb.setup(data, p, frozen, fn, solver)
        if i < 0:
            exposure, dev = eb.tune(state, data, k)
        else:
            levels = sorted(set([0.0, 1.0, exposure]))
            if exposure:
                levels.append(-exposure)
            parts = [
                eb.evaluate(
                    state,
                    data,
                    32,
                    12100 + k * 10 + i + 100 * j,
                    levels,
                    (1, 8, 32, 64),
                )
                for j in range(3)
            ]
            blocks.append(parts)
    # Average Monte Carlo replicates within each block before pooling counts.
    mean = []
    for parts in blocks:
        block = {}
        for key in parts[0]:
            block[key] = dict(
                changes=np.mean([x[key]["changes"] for x in parts], 0).tolist(),
                scores={
                    h: np.mean([x[key]["scores"][h] for x in parts], 0).tolist()
                    for h in parts[0][key]["scores"]
                },
            )
        mean.append(block)
    return po.combine(models, rows), dict(
        exposure=exposure, dev=dev, replicates=blocks, summary=eb.combine(mean)
    )


def save(results):
    for i, key in enumerate(("path_objective", "exchange_bridge")):
        (rev.OUT / (key + ".json")).write_text(
            json.dumps({str(k): v[i] for k, v in results.items()}, allow_nan=False)
            + "\n"
        )


def main(root):
    rev.torch.set_num_threads(1)
    with tempfile.TemporaryDirectory() as d:
        fn, solver = compile_chain(d), rev.mc.compile_solver(d)
        save({k: study(raw(root, k, solver), k, fn, solver) for k in (1, 2)})


if __name__ == "__main__":
    main(Path(sys.argv[1]))
