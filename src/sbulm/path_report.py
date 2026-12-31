"""Paired block intervals for the three synthetic ULTRA-SR diagnostics."""

import json
import numpy as np
from .retention_law import read, OUT


def summarize(rows, idx):
    def agg(a):
        return np.asarray(a, dtype=float)[idx].sum(1)

    def total(key):
        return agg([r[key] for r in rows])

    c = np.array([r["counts"] for r in rows])
    z = agg(c.sum(2))
    end = agg(c[:, :, 7])
    out = dict(
        f1=200 * z[:, 0] / z[:, 1:].sum(1),
        endpoint=200 * end[:, 0] / end[:, 1:].sum(1),
        precision=100 * z[:, 0] / z[:, 1],
        recall=100 * z[:, 0] / z[:, 2],
        gain=total("gain"),
        lost=total("lost"),
        replaced=total("replaced"),
    )
    if "pairs" in rows[0]:
        out["pairs"] = total("pairs")
    if "proposed" in rows[0]:
        out.update(
            exact_f1=200 * total("exact") / (total("active") + total("proposed")),
            exact=total("exact"),
            long_exact=total("long_exact"),
            long_n=total("long_n"),
            active=total("active"),
            proposed=total("proposed"),
        )
    for key in ["path", "frame"]:
        if key in rows[0]:
            out[key] = agg([r[key] * r["n"] for r in rows]) / total("n")
    return out


def report(k):
    pairs = [r for r in read("crossing_pairs")["rows"] if r["k"] == k]
    paths = read("path_decisions")[str(k)]["rows"]
    extra = read("corridor_test")[str(k)]
    t = np.arange(41)
    for d in (pairs, paths, extra):
        np.testing.assert_equal([r["start"] for r in d], 12 * t)
    rng = np.random.default_rng(148)
    draws = (rng.integers(41, size=(10000, 9, 1)) + np.arange(5)) % 41
    idx = np.vstack([t, draws.reshape(10000, -1)[:, :41]])
    curves = {}
    for d, names in [
        (pairs, ["learned", "oracle"]),
        (paths, [x for x in paths[0] if x != "start"]),
        (extra, ["nearest", "ranked", "nearest_matched", "ranked_matched"]),
    ]:
        for m in names:
            curves[m] = summarize([r[m] for r in d], idx)
    truth = np.array([r["true"] for r in extra])[idx].sum(1)
    for method in ["whole", "nearest", "ranked"]:
        vals = [
            r["base"] + (0 if method == "whole" else r[method]["added"]) for r in extra
        ]
        curves[method]["coverage"] = 100 * np.array(vals)[idx].sum(1) / truth
    intervals = {}
    for a, b in [
        ("whole_matched", "physical"),
        ("whole_matched", "frames_matched"),
        ("ranked_matched", "whole_matched"),
        ("ranked_matched", "physical"),
        ("learned", "physical"),
        ("whole", "physical"),
        ("whole", "frames"),
        ("whole", "terminal"),
        ("positive", "physical"),
        ("exact_decision", "physical"),
        ("exact_decision", "whole"),
        ("ranked", "nearest"),
        ("ranked", "whole"),
    ]:
        contrast = {}
        for key, v in curves[a].items():
            if key not in curves[b] or key in [
                "gain",
                "lost",
                "replaced",
                "proposed",
                "active",
                "long_n",
            ]:
                continue
            delta = v - curves[b][key]
            contrast[key] = [
                float(delta[0]),
                *np.quantile(delta[1:], [0.025, 0.975]).tolist(),
            ]
        intervals[a + "-" + b] = contrast
    return dict(
        metrics={m: {k: float(v[0]) for k, v in x.items()} for m, x in curves.items()},
        contrasts=intervals,
    )


if __name__ == "__main__":
    (OUT / "path_report.json").write_text(json.dumps([report(1), report(2)]) + "\n")
