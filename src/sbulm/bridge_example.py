"""Choose a conditional bridge by sampled midpoint diversity, without labels."""

from collections import Counter
import json
from pathlib import Path
import sys, tempfile
import numpy as np
from .policy_study import (
    Chain,
    decide,
    trace,
    sample_covers,
    bridge,
    rev,
    compile_chain,
    candidates,
)


def illustrate(g, pos, model, fn, solver):
    i, j, t = g["i"], g["j"], g["time"]
    _, p, z = Chain(i, j, fn).infer(g["x"] @ model["coef"], 64, 11520)
    selected = decide(g, p, model["cut"], solver)
    dest = list(trace(t, selected))[2]
    mid = []
    for q in sample_covers(g, z):
        u = trace(t, q)
        next(u)
        m = next(u)
        d = next(u)
        mid.append(np.where((dest >= 0) & (d == dest), m, -2))
    mid = np.array(mid)

    # Most balanced two detected midpoints. Break ties by detection index.
    def balance(col):
        counts = Counter(col[col >= 0]).most_common(2)
        return counts[-1][1] if len(counts) > 1 else 0

    start = int(np.argmax([balance(col) for col in mid.T]))
    end = int(dest[start])
    paths = Counter(tuple(map(int, q)) for _, q in bridge(g, z, start, end))
    records = []
    for path, count in paths.most_common():
        idx = list(path)
        records.append(
            dict(
                count=count,
                frames=(t[idx] - t[start]).tolist(),
                relative=(pos[idx] - pos[start]).tolist(),
            )
        )
    return dict(
        start=start,
        end=end,
        frame=int(t[start]),
        paths=records,
        accepted=sum(paths.values()),
        draws=len(z),
    )


def main(root):
    rev.torch.set_num_threads(1)
    cfg, dev, (frames, _) = rev.lr.u.prepare(root, 2)
    prior = json.loads((rev.OUT / "bridge_transfer.json").read_text())["long"]["2"]
    pars = json.loads((rev.OUT / "adjacent_revision.json").read_text())["2"]["demo"][1]
    model = json.loads((rev.OUT / "adaptive_policy.json").read_text())["2"]["models"][
        "adaptive"
    ]
    raw = rev.build(frames[:128], cfg["r"], rev.lr.train(dev, cfg["r"], False), prior)
    with tempfile.TemporaryDirectory() as d:
        fn, solver = compile_chain(d), rev.mc.compile_solver(d)
        result = illustrate(
            candidates(raw, pars, solver), raw["pos"], model, fn, solver
        )
    (rev.OUT / "bridge_example.json").write_text(
        json.dumps(result, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
