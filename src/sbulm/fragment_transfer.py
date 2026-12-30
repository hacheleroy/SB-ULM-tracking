"""Reproduce the fragment and local IQ experiments."""

from pathlib import Path
import json, sys
import numpy as np
from . import fragment_law as f, long_returns as lr, masked_iq as iq
from .bridge_transfer import panels, output, navy, grey, teal, blue, rust, OUT


def blocks(root, k, d, demo, prepared):
    cfg, dev, test = prepared
    a, b = dev if demo else test
    path = (
        root / "test_data" / ("net_002" if k == 1 else "net_001")
        if demo
        else root / "challenge_data" / f"simu{k}"
    )
    raw, _, grid, r = lr.u.load(path)
    ranges = (
        [slice(l, None, 2) for l in (0, 1)]
        if demo
        else [slice(l, l + 128) for l in range(0, 500, 128)]
    )
    for sl in ranges:
        g = f.graph(a[sl], raw[sl], grid, r, d["gate"])
        ids = lr.u.observations(a[sl], b[sl], r, False)[1]
        yield g, f.labels(g, ids, b[sl]), ids, b[sl]


def tracking(root, prior):
    inputs = {k: lr.u.prepare(root, int(k)) for k in prior}
    dev = {
        k: [(g, n) for g, n, _, _ in blocks(root, int(k), d, True, inputs[k])]
        for k, d in prior.items()
    }
    pooled = sum(dev.values(), [])
    models = {
        name: f.train(pooled, cols)
        for name, cols in [
            ("motion", [1, 2, 3, 4, 5, 6, 7, 10]),
            ("amplitude", list(range(1, 11))),
            ("acceleration", list(range(1, 17))),
            ("full", list(range(1, 22))),
        ]
    }
    results = {}
    for k, d in prior.items():
        cut, conf = f.thresholds(dev[k], models["full"])
        scores = []
        cfg, demo, (movie, _) = inputs[k]
        basic = lr.train(demo, cfg["r"], False)
        runs = {key: [] for key in ("fixed", "adaptive", "hybrid", "shuffle")}
        for g, n, ids, truth in blocks(root, int(k), d, False, inputs[k]):
            logit = {"logistic": g.X[:, :10] @ np.array(d["stitch_weights"])}
            logit.update({key: model(g) for key, model in models.items()})
            stats = {}
            for key, s in logit.items():
                p, stop = lr.beliefs(g.i, g.j, s, len(g.q))
                stats[key] = f.calibration(g, n, p, stop)
                if key == "full":
                    confidence = p
            fixed = f.decide(g, logit["full"], cut)
            adaptive = f.decide(g, confidence, conf)
            start = sum(d["lengths"][: len(scores)])
            mixed, random, stats["arbitration"] = f.hybrid(
                movie[start : start + len(ids)], cfg["r"], basic, adaptive
            )
            for key, q in [("hybrid", mixed), ("shuffle", random)]:
                assert len(np.unique(q[q >= 0])) == (q >= 0).sum()
                runs[key].append(
                    lr.evaluate(
                        g.off, q, np.broadcast_to(d["prior"], (len(q), 3)), ids, truth
                    )
                )
            # The physical track is retained exactly on all rejected tails.
            for name, q in [("fixed", fixed), ("adaptive", adaptive)]:
                assert np.all(q[g.q >= 0] == g.q[g.q >= 0])
                assert len(np.unique(q[q >= 0])) == (q >= 0).sum()
                runs[name].append(
                    lr.evaluate(
                        g.off, q, np.broadcast_to(d["prior"], (len(q), 3)), ids, truth
                    )
                )
            stats["switch"] = dict(
                changed=int((fixed != adaptive).sum()),
                accepted=int((adaptive != g.q).sum()),
                fixed=int((fixed != g.q).sum()),
            )
            scores.append(stats)

        def summary(rows):
            return {
                k: v
                for k, v in lr.reduce_rows(rows).items()
                if k in ("gap", "identity", "tracks")
            }

        report = lr.include_all(
            dict(
                lengths=d["lengths"],
                blocks=[
                    {name: summary([rows[t]]) for name, rows in runs.items()}
                    for t in range(len(scores))
                ],
                summary={name: summary(rows) for name, rows in runs.items()},
            ),
            inputs[k][2][1],
        )
        for key in ("history", "stitched", "links"):
            report["summary"][key] = {
                m: d["summary"][key][m] for m in ("gap", "identity", "tracks")
            }
        aggregates = {}
        for key in ["logistic", *models]:
            rows = [s[key] for s in scores]
            agg = {
                a: sum(r[a] for r in rows) for a in ("tails", "positive", "expected")
            }
            for field, w in [
                ("nll", "tails"),
                ("brier", "tails"),
                ("link_nll", "positive"),
            ]:
                agg[field] = sum(r[field] * r[w] for r in rows if r[w]) / agg[w]
            aggregates[key] = agg
        results[k] = dict(
            **report,
            dev_links=sum(int((n[g.i] == g.j).sum()) for g, n in dev[k]),
            cut=cut,
            confidence=conf,
            distribution=aggregates,
            details=scores,
        )
    return results


def main(root, mouse):
    from . import local_innovations as loc, phase_reconnection

    prior = json.loads((OUT / "bridge_transfer.json").read_text())["long"]
    long = tracking(root, prior)
    iq.rb.acquire(mouse)
    fields = loc.summarize({str(k): loc.run(mouse, k) for k in iq.TEST})
    data = dict(long=long, iq=fields, phase=phase_reconnection.run(mouse))
    (OUT / "fragment_transfer.json").write_text(
        json.dumps(data, indent=2, default=float, allow_nan=False) + "\n"
    )
    figures(data)


def figures(data):
    d = data["long"]
    fig, (a, b, c) = panels(
        [
            "Choice Brier score ↓",
            "2.84 MHz   ·   identity F1 (%)",
            "7.24 MHz   ·   identity F1 (%)",
        ]
    )
    names = ["logistic", "motion", "amplitude", "acceleration", "full"]
    x = np.arange(len(names))
    for k, color, offset in [("1", blue, -0.19), ("2", teal, 0.19)]:
        a.bar(
            x + offset,
            [d[k]["distribution"][m]["brier"] for m in names],
            0.37,
            color=color,
        )
    a.set_xticks(
        x,
        ["Logistic", "Motion", "+ Amp.", "+ Accel.", "+ Patch"],
        rotation=22,
        ha="right",
    )
    a.text(0.03, 0.97, "2.84 MHz", transform=a.transAxes, color=blue, va="top", size=9)
    a.text(0.36, 0.97, "7.24 MHz", transform=a.transAxes, color=teal, va="top", size=9)
    a.set_ylim(0, 0.289)
    for k, ax in [("1", b), ("2", c)]:
        for key, name, color, style in [
            ("history", "Velocity", grey, "--"),
            ("stitched", "Logistic", navy, "-"),
            ("links", "Neural only", blue, "-."),
            ("shuffle", "Shuffled switches", "#ad8a65", ":"),
            ("adaptive", "Open tails", rust, "--"),
            ("hybrid", "Adaptive hybrid", teal, "-"),
        ]:
            y = [
                100 * d[k]["summary"][key]["identity"][str(h)]["all_f1"]
                for h in lr.LAGS
            ]
            ax.plot(
                range(len(y)),
                y,
                style,
                marker="o" if key == "hybrid" else None,
                ms=4,
                color=color,
                label=name,
                lw=2 if key == "hybrid" else 1.6,
            )
        ax.set_xticks(range(len(y)), lr.LAGS)
        ax.set_xlabel("Lag (frames)", size=9.5)
        ax.set_ylim(0, 50)
    output(fig, b, "fragment_law")
    s = data["iq"]
    fig, axes = panels(["Native peak regions", "Coherent source", "Scrambled phase"])
    for ax, field in zip(axes, ("peaks", "coherent", "scrambled")):
        for key, name, col, marker, offset in [
            ("global", "All training pixels", blue, "o", -0.17),
            ("random", "Random subset", grey, "x", 0),
            ("local", "Peak subset", rust, "^", 0.17),
        ]:
            delta = []
            for animal in s["animals"]:
                rows = [
                    row["scores"]
                    for k, row in s["rows"].items()
                    if (15 if k == "25" else int(k)) == animal
                ]
                delta.append(
                    np.mean([r[key][field] - r["background"][field] for r in rows])
                )
            ax.scatter(
                np.arange(len(delta)) + offset,
                1000 * np.array(delta),
                marker=marker,
                label=name,
                color=col,
                s=29,
            )
        ax.axhline(0, lw=1.1, color=navy)
        ax.set_xticks(range(len(delta)), s["animals"])
        ax.set_xlabel("Mouse", size=9.5)
    axes[0].set_ylabel("ΔNMSE × 1,000   (lower is better)", size=9)
    fig.subplots_adjust(left=0.075)
    output(fig, axes[0], "local_innovations")


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
