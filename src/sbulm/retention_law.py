"""Separate reference overlap from joint detection using archived ULTRA-SR moments."""

import json
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares

OUT = Path("results/long_bridge")
LAGS = np.array([1, 8, 32, 64])


def read(key):
    return json.loads((OUT / (key + ".json")).read_text())


def moments(k):
    paths = read("path_objective")[k]["blocks"]
    draws = read("exchange_bridge")[k]
    rows = []
    for block, rep, T in zip(
        paths, draws["replicates"], (128, 128, 128, 116), strict=True
    ):
        data = []
        for h in LAGS:
            m = np.mean(
                [r[str(draws["exposure"])]["scores"][str(h)] for r in rep], axis=0
            )
            n, _, pred, hit, true = m
            physical = block["stats"]["joint"][str(h)][2]
            assert 0 <= hit <= true <= min(physical, n)
            data.append([T - h, physical, true, n, pred, hit])
        rows.append(data)
    return np.array(rows)


def fit(rows):
    # Expected reference pairs per eligible frame. The two amplitudes
    # absorb source density; lifetime classes are size-biased at enrollment.
    frames, physical, true, n, *_ = rows.sum(axis=0).T

    def overlap(p):
        a, b, r, s = p
        return a * np.exp(-r * LAGS) + b * np.exp(-s * LAGS)

    def seen(p):
        floor, weight, rate = p
        return floor + (1 - floor) * weight * np.exp(-rate * LAGS)

    rate = physical / frames
    cap = 2 * rate.max()
    p = least_squares(
        lambda x: overlap(x) / rate - 1,
        [cap / 4, cap / 4, 0.008, 0.055],
        bounds=(0, [cap, cap, 1, 1]),
    ).x
    d = least_squares(
        lambda x: seen(x) - true / physical, [0.2, 0.1, 0.1], bounds=(0, 1)
    ).x
    # A single-hazard control trained on detected pairs only.
    target = true / n
    g = least_squares(
        lambda x: x[0] * np.exp(-x[1] * LAGS) - target, [0.5, 0.03], bounds=(0, 1)
    ).x
    # Population rate of source peaks per frame estimated only on training blocks.
    density = n[0] / frames[0]
    return dict(
        mixture=p.tolist(),
        joint_detection=d.tolist(),
        source_rate=density,
        geometric=(g[0] * np.exp(-g[1] * LAGS)).tolist(),
        independent=(overlap(p) * true.sum() / physical.sum() / density)
        .clip(0, 1)
        .tolist(),
        latent=(overlap(p) * seen(d) / density).clip(0, 1).tolist(),
    )


def experiment(rows):
    folds = []
    for i, row in enumerate(rows):
        fitrow = fit(np.delete(rows, i, axis=0))
        folds.append(fitrow)
    f, a, b, n, p, h = rows.transpose(2, 0, 1)
    target = b / n
    out = {}
    for method in ("old", "geometric", "independent", "latent"):
        forecast = p / n if method == "old" else np.array([q[method] for q in folds])
        out[method] = dict(
            forecast=(np.sum(n * forecast, 0) / n.sum(0)).tolist(),
            mae=(abs(forecast - target)).mean(0).tolist(),
            bias=(forecast - target).mean(0).tolist(),
        )
    return dict(
        lags=LAGS.tolist(),
        folds=folds,
        methods=out,
        target=(b.sum(0) / n.sum(0)).tolist(),
        pair_capture=(b.sum(0) / a.sum(0)).tolist(),
        hit_fraction=(h.sum(0) / b.sum(0)).tolist(),
        counts=rows.tolist(),
    )


if __name__ == "__main__":
    r = {k: experiment(moments(k)) for k in ("1", "2")}
    (OUT / "retention_law.json").write_text(json.dumps(r, indent=2) + "\n")
    for k, v in r.items():
        print(
            k,
            "detected",
            np.round(v["pair_capture"], 4),
            "hit",
            np.round(v["hit_fraction"], 4),
        )
        for m, a in v["methods"].items():
            print(m, np.round(a["forecast"], 4), np.round(a["mae"], 4))
