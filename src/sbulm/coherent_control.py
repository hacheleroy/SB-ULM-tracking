"""Reconcile neural pair controls through a probability law on complete covers."""

import sys, json, time, tempfile
from pathlib import Path
import numpy as np
import torch
from torch import nn
import matplotlib.pyplot as plt
from .neural_control import (
    OUT,
    compile_control,
    compile_pass,
    terms,
    inputs,
    coefficients,
    estimate,
    choose,
    sample,
    measured,
    learn,
    train_detector,
    movies,
    track,
    teachers,
    fit,
    encode,
    matrix,
    mode,
)


def load_net():
    state = json.loads((OUT / "neural_control.json").read_text())["weights"]["Signed"]
    net = nn.Sequential(nn.Linear(8, 12), nn.SiLU(), nn.Linear(12, 2))
    net.load_state_dict({k: torch.tensor(v) for k, v in state.items()})
    return net.eval()


def incidence(s, t, ids):
    # A track is identified by its terminal detection. Keep distinct singletons.
    b, n = s.shape
    if len(t) != n or np.any((s < 0) | (s > n)):
        raise ValueError("invalid shape or destination")
    r, c = np.where(s < n)
    if (
        np.any(t[c] >= t[s[r, c]])
        or np.bincount(r * n + s[r, c], minlength=n * b).max() > 1
    ):
        raise ValueError("time order or exclusivity")
    end = np.where(s < n, s, np.arange(n))
    for _ in range((n - 1).bit_length()):
        end = np.take_along_axis(end, end, axis=1)
    return end[:, ids[0]] == end[:, ids[1]]


def simplex(x):
    u = -np.sort(-x)
    v = (np.cumsum(u) - 1) / np.arange(1, len(x) + 1)
    return np.maximum(x - v[np.flatnonzero(u > v)[-1]], 0.0)


def project(a, target, steps=80):
    # Project onto the convex hull of sampled covers. Fixed entries do not
    # affect the optimizer. Centering reduces the gradient Lipschitz bound.
    w = np.full(len(a), 1 / len(a))
    sel = a.any(0) & ~a.all(0)
    if not sel.any():
        return a[0].astype(float), w, 0.0
    h = a[:, sel].astype(float)
    mu = h.mean(0)
    h -= mu
    g = h @ h.T
    c = h @ (target[sel] - mu)
    lip = np.abs(g).sum(1).max()
    y = w.copy()
    for i in range(steps):
        u = simplex(y - (g @ y - c) / lip)
        y = u + i / (i + 3) * (u - w)
        w = u
    w /= w.sum()
    grad = g @ w - c
    gap = float(w @ grad - grad.min())
    pred = a[0].astype(float)
    pred[sel] = mu + w @ h
    return pred, w, gap


def reconcile(s, t, ids, raw, signed):
    # The raw frequencies identify all nonconstant coordinates of the hull.
    active = (raw > 0) & (raw < 1)
    h = incidence(s, t, tuple(i[active] for i in ids))
    pred = raw.copy()
    pred[active], w, gap = project(h, signed[active])
    return pred, w, gap


def violations(v, ids, t):
    # Necessary but insufficient marginal check: at most one partner in any frame.
    u = np.zeros((len(t), len(t)))
    u[ids] = v
    x = (u + u.T) @ np.eye(int(t.max()) + 1)[t]
    return int((x > 1 + 1e-8).sum()), int(((v < -1e-8) | (v > 1 + 1e-8)).sum())


def run(root, detector, event, net, rows):
    selector = learn([r for r in rows if r[0] == 10])
    cv = load_net()
    result = []
    with tempfile.TemporaryDirectory() as folder:
        fn = compile_control(folder)
        prev = compile_pass(folder)
        for mouse in [11, 12]:
            for k, case in measured(root, mouse, detector):
                g, _, _ = encode(event, case)
                z = matrix(g)
                n = len(z)
                t = case[1][0].astype(int)
                start = mode(z)
                seed = mouse * 100000 + k * 100
                ids, _ = inputs(z, t)
                far = (t[ids[1]] - t[ids[0]]) >= 8
                refs = []
                for j, initial in enumerate([start, np.full(n, n)]):
                    s = sample(
                        net, selector, z, initial, seed + j, j, 131072, 256, 32768
                    )
                    refs.append(
                        estimate(prev, z, s, choose(z, selector, "Raw", 0))[ids]
                    )
                ref = np.mean(refs, 0)
                data = dict(mouse=mouse, tile=k, n=n, ess=[], gap=[])
                values = {}
                times = {}
                clock = lambda: time.process_time() * 1000
                for r in range(6):
                    tick = clock()
                    s = sample(net, selector, z, start, seed + 20 + r, 1, 14336, 128)
                    common = clock() - tick
                    tick = clock()
                    v = terms(fn, z, s, t)[:, ids[0], ids[1]]
                    with torch.no_grad():
                        a = coefficients(cv, inputs(z, t)[1], False).numpy()
                    signed = v[0] + (a * v[1:].T).sum(1)
                    cost = common + clock() - tick
                    times.setdefault("Signed", []).append(cost)
                    tick = clock()
                    proj, w, gap = reconcile(s, t, ids, v[0], signed)
                    times.setdefault("Coherent", []).append(cost + clock() - tick)
                    data["ess"].append(float(1 / (w @ w)))
                    data["gap"].append(gap)
                    h = incidence(s, t, ids)
                    np.testing.assert_allclose(w @ h, proj, atol=1.0e-10)
                    np.testing.assert_allclose(h.mean(0), v[0], atol=1.0e-10)
                    assert w.min() >= 0 and abs(w.sum() - 1) < 1.0e-10
                    vals = {
                        "Raw": v[0],
                        "Signed": signed,
                        "Clip": signed.clip(0, 1),
                        "Coherent": proj,
                    }
                    tick = clock()
                    vals["Full"] = estimate(prev, z, s, choose(z, selector, "Full", 0))[
                        ids
                    ]
                    times.setdefault("Full", []).append(common + clock() - tick)
                    tick = clock()
                    extra = sample(
                        net, selector, z, start, seed + 20 + r, 1, 20480, 128
                    )
                    vals["Extended"] = estimate(
                        prev, z, extra, choose(z, selector, "Full", 0)
                    )[ids]
                    times.setdefault("Extended", []).append(clock() - tick)
                    tick = clock()
                    longer = sample(
                        net, selector, z, start, seed + 20 + r, 1, 23040, 128
                    )
                    vals["LongRaw"] = estimate(
                        prev, z, longer, choose(z, selector, "Raw", 0)
                    )[ids]
                    times.setdefault("LongRaw", []).append(clock() - tick)
                    for tag, u in vals.items():
                        values.setdefault(tag, []).append(u)
                for tag, a in values.items():
                    a = np.stack(a)
                    err = (a - ref) ** 2
                    bad, invalid = np.sum([violations(v, ids, t) for v in a], 0)
                    data[tag] = dict(
                        pair=float(err.sum() / 6 / n),
                        long=float(err[:, far].sum() / 6 / n),
                        variance=float(a[:, far].var(0, ddof=1).sum() / n),
                        exclusive=int(bad),
                        bounds=int(invalid),
                        cpu=times.get(tag, []),
                    )
                result.append(data)
                print(
                    mouse,
                    k,
                    [round(data[tag]["long"], 6) for tag in values],
                    flush=True,
                )
    (OUT / "coherent_control.json").write_text(json.dumps(result, allow_nan=False))
    plot(result)


def plot(rows):
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.8), layout="constrained")
    for j, (tag, c) in enumerate(
        zip(
            ["Full", "Extended", "LongRaw", "Signed", "Coherent"],
            ["#657a99", "#b97a4e", "#87609b", "#363a56", "#007964"],
        )
    ):
        for b, key, title in zip(
            ax,
            ["long", "variance", "cpu"],
            ["Long-range error", "Repeat variance", "Median CPU (ms)"],
        ):
            vals = [
                (np.median if key == "cpu" else np.mean)(
                    [r[tag][key] for r in rows if r["mouse"] == m]
                )
                for m in [11, 12]
            ]
            b.bar(np.arange(2) + 0.16 * (j - 2), vals, 0.15, color=c, label=tag)
            b.set(xticks=range(2), xticklabels=["Mouse 11", "Mouse 12"], title=title)
            b.spines[["top", "right"]].set_visible(False)
    fig.legend(
        *ax[0].get_legend_handles_labels(),
        loc="outside lower center",
        ncol=5,
        frameon=False
    )
    fig.savefig(OUT / "coherent_control.png", dpi=150)


if __name__ == "__main__":
    torch.set_num_threads(1)
    root = Path(sys.argv[1])
    detector = train_detector(movies(track(np.load(root / "iq10.npy")), 320, 630))
    event = fit(root, detector)
    run(root, detector, event, *teachers(root, detector, event))
