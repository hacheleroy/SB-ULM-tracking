"""Rebuild both ULTRA-SR studies directly from the extracted challenge archives."""

import json, sys, tempfile
from pathlib import Path
from . import propose_links as pl, track_persistence as tp
from .cover_chain import rev, compile_chain, candidates


def read(name, k):
    return json.loads((rev.OUT / (name + ".json")).read_text())[str(k)]


def run(root, k, fn, solver):
    cfg, dev, test = rev.lr.u.prepare(root, k)
    prior = json.loads((rev.OUT / "bridge_transfer.json").read_text())["long"][str(k)]
    pars = read("adjacent_revision", k)["demo"][1]
    r = cfg["r"]
    fit = rev.lr.train(dev, r, False)
    cached = {}

    def get(idx):
        a, b = dev if idx < 0 else test
        sl = slice(None) if idx < 0 else slice(idx * 128, (idx + 1) * 128)
        g = rev.build(a[sl], r, fit, prior)
        raw = candidates(g, pars, solver)
        ids = rev.lr.u.observations(a[sl], b[sl], r, False)[1]
        cached[idx] = (raw, ids)
        return pl.pool(raw, a[sl], r), ids, b[sl]

    z, ids, gt = get(-1)
    w = pl.potential(z, ids)
    extra = pl.potential(z, ids, True)
    cut, trials = pl.tune(z, pl.probabilities(z, w), ids, gt, solver)
    rows = []
    for i in range(4):
        z, ids, gt = get(i)
        p = pl.probabilities(z, w)
        rows.append(
            pl.audit(
                z,
                p,
                ids,
                gt,
                cut,
                solver,
                11700 + k * 10 + i,
                pl.probabilities(z, extra, True),
            )
        )
    proposal = dict(
        beta=w.tolist(),
        extra=extra.tolist(),
        cut=cut,
        trials=trials,
        blocks=rows,
        summary=pl.summary(rows),
    )
    persistent = tp.study(cached.__getitem__, k, fn, solver, read("adaptive_policy", k))
    return proposal, persistent


def main(root):
    rev.torch.set_num_threads(1)
    with tempfile.TemporaryDirectory() as d:
        fn, solver = compile_chain(d), rev.mc.compile_solver(d)
        result = {str(k): run(root, k, fn, solver) for k in (1, 2)}
    for i, name in enumerate(["propose_links", "track_persistence"]):
        (rev.OUT / (name + ".json")).write_text(
            json.dumps({k: v[i] for k, v in result.items()}, allow_nan=False) + "\n"
        )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
