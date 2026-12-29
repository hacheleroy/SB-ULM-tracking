"""Stationary path controls with learned coefficients on held-out graphs."""

import json, sys, tempfile, subprocess, ctypes as ct, time
from pathlib import Path
import numpy as np
import torch
from torch import nn
import matplotlib.pyplot as plt
from .sparse_identity import (
    compile_pass,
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
    OUT,
)


def compile_control(folder):
    lib = Path(folder) / "control.so"
    subprocess.run(
        [
            "g++",
            "-std=c++17",
            "-O3",
            "-shared",
            "-fPIC",
            str(Path(__file__).with_name("path_control.cpp")),
            "-o",
            str(lib),
        ],
        check=True,
    )
    fn = ct.CDLL(str(lib)).controls
    arg = lambda t: np.ctypeslib.ndpointer(t, flags="C_CONTIGUOUS")
    fn.argtypes = [
        ct.c_int,
        ct.c_int,
        arg(np.int32),
        arg(np.float64),
        arg(np.int32),
        arg(np.float64),
    ]
    fn.restype = ct.c_int
    return fn


def terms(fn, z, s, t):
    n = len(z)
    if (
        z.shape != (n, n + 1)
        or t.shape != (n,)
        or not len(s)
        or s.shape != (len(s), n)
        or np.any(z[:, -1] != 0)
    ):
        raise ValueError("invalid shape or stop")
    v = np.zeros((3, n, n))
    if fn(
        n,
        len(s),
        np.ascontiguousarray(s, np.int32),
        np.ascontiguousarray(z, float),
        np.ascontiguousarray(t, np.int32),
        v,
    ):
        raise ValueError("invalid graph or cover")
    v[2] /= np.maximum(1, t[None, :] - t[:, None])
    v[1] -= v[0]
    return v


def inputs(z, t):
    w = np.exp(z[:, :-1])
    i, j = np.where(t[:, None] < t[None, :])

    def feat(a):
        u = 1 + a.sum(1)
        return np.stack([1 / u, 1 - (1 + (a * a).sum(1)) / u**2, np.log(u) / 10], 1)

    d = t[j] - t[i]
    return (i, j), torch.Tensor(
        np.column_stack([feat(w)[i], feat(w.T)[j], d / 48, 1 / d])
    )


def coefficients(net, x, bounded):
    h = net(x)
    if bounded:
        return torch.softmax(torch.cat([h, torch.zeros_like(h[:, :1])], 1), 1)[:, :2]
    return torch.stack([2 * torch.tanh(h[:, 0]), 8 * torch.tanh(h[:, 1])], 1)


def train(records, bounded, constant=False, lag=False):
    torch.manual_seed(741)
    x, v = map(torch.cat, zip(*records))
    # Drop exactly zero terms in the training loss only.
    k = v.abs().sum((1, 2)) > 0
    x = x[k]
    v = v[k]
    if lag:
        x = x[:, -2:]
    net = nn.Sequential(nn.Linear(x.shape[1], 12), nn.SiLU(), nn.Linear(12, 2))
    if constant:
        net = nn.Linear(8, 2)
        nn.init.zeros_(net.weight)
        net.weight.requires_grad_(False)
    opt = torch.optim.Adam(net.parameters(), lr=0.025)
    for _ in range(250):
        a = coefficients(net, x, bounded)
        adj = v[:, :, 0] + (v[:, :, 1:] * a[:, None]).sum(2)
        loss = adj.square().sum() / v[:, :, 0].square().sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


def run(root, detector, event, net, rows):
    selector = learn([r for r in rows if r[0] == 10])
    records = []
    result = []
    with tempfile.TemporaryDirectory() as folder:
        fn = compile_control(folder)
        prev = compile_pass(folder)
        for mouse in [10, 11, 12]:
            for k, case in measured(root, mouse, detector):
                g, _, _ = encode(event, case)
                z = matrix(g)
                n = len(z)
                t = case[1][0]
                start = mode(z)
                seed = mouse * 100000 + k * 100
                ids, x = inputs(z, t)
                far = (t[ids[1]] - t[ids[0]]) >= 8
                if mouse == 10:
                    runs = []
                    for r in range(10):
                        s = sample(
                            net, selector, z, start, seed + 20 + r, 1, 14336, 128
                        )
                        runs.append(terms(fn, z, s, t)[:, ids[0], ids[1]].T)
                    v = torch.Tensor(np.stack(runs, 1))
                    records.append((x, (v - v.mean(1, keepdim=True)) / np.sqrt(n)))
                    continue
                refs = []
                for j, initial in enumerate([start, np.full(n, n)]):
                    s = sample(
                        net, selector, z, initial, seed + j, j, 131072, 256, 32768
                    )
                    refs.append(
                        estimate(prev, z, s, choose(z, selector, "Raw", 0))[ids]
                    )
                ref = np.mean(refs, 0)
                data = dict(mouse=mouse, tile=k, n=n)
                values = {}
                times = {}
                for r in range(6):

                    def clock():
                        return time.process_time() * 1000

                    tick = clock()
                    s = sample(net, selector, z, start, seed + 20 + r, 1, 14336, 128)
                    common = clock() - tick
                    tick = clock()
                    full = estimate(prev, z, s, choose(z, selector, "Full", 0))[ids]
                    times.setdefault("Full", []).append(common + clock() - tick)
                    tick = clock()
                    v = terms(fn, z, s, t)[:, ids[0], ids[1]]
                    cost = common + clock() - tick
                    np.testing.assert_allclose(full, v[0] + v[1], atol=1.0e-10)
                    vals = {"Raw": v[0], "Full": full, "AllLinks": v[0] + v[2]}
                    times.setdefault("AllLinks", []).append(cost)
                    for tag, m in models.items():
                        tick = clock()
                        with torch.no_grad():
                            a = coefficients(
                                m,
                                (
                                    inputs(z, t)[1][:, -2:]
                                    if tag == "Lag"
                                    else inputs(z, t)[1]
                                ),
                                tag == "Bounded",
                            ).numpy()
                        vals[tag] = v[0] + (a * v[1:].T).sum(1)
                        times.setdefault(tag, []).append(cost + clock() - tick)
                    tick = clock()
                    vals["Clipped"] = vals["Signed"].clip(0, 1)
                    times.setdefault("Clipped", []).append(
                        times["Signed"][-1] + clock() - tick
                    )
                    tick = clock()
                    extra = sample(
                        net, selector, z, start, seed + 20 + r, 1, 16640, 128
                    )
                    vals["Extended"] = estimate(
                        prev, z, extra, choose(z, selector, "Full", 0)
                    )[ids]
                    times.setdefault("Extended", []).append(clock() - tick)
                    for tag, u in vals.items():
                        values.setdefault(tag, []).append(u)
                for tag, a in values.items():
                    a = np.stack(a)
                    err = (a - ref) ** 2
                    data[tag] = dict(
                        pair=float(err.sum() / 6 / n),
                        long=float(err[:, far].sum() / 6 / n),
                        variance=float(a[:, far].var(0, ddof=1).sum() / n),
                        invalid=int(((a < -1e-8) | (a > 1 + 1e-8)).sum()),
                        total=a.size,
                        cpu=times.get(tag, []),
                    )
                result.append(data)
                print(
                    mouse,
                    k,
                    [round(data[tag]["long"], 6) for tag in values],
                    flush=True,
                )
            if mouse == 10:
                models = {
                    "Scalar": train(records, False, True),
                    "Lag": train(records, False, lag=True),
                    "Bounded": train(records, True),
                    "Signed": train(records, False),
                }
                print("trained", flush=True)
    state = {
        tag: {k: v.tolist() for k, v in m.state_dict().items()}
        for tag, m in models.items()
    }
    (OUT / "neural_control.json").write_text(
        json.dumps(dict(weights=state, tiles=result), allow_nan=False)
    )
    plot(result)


def plot(rows):
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.8), layout="constrained")
    for j, (tag, c) in enumerate(
        zip(
            ["Full", "Extended", "Scalar", "Lag", "Signed", "Clipped"],
            ["#657a99", "#b97a4e", "#884e8a", "#609fbb", "#363a56", "#007964"],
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
            b.bar(np.arange(2) + 0.135 * (j - 2.5), vals, 0.13, color=c, label=tag)
            b.set(xticks=range(2), xticklabels=["Mouse 11", "Mouse 12"], title=title)
            b.spines[["top", "right"]].set_visible(False)
    fig.legend(
        *ax[0].get_legend_handles_labels(),
        loc="outside lower center",
        ncol=6,
        frameon=False
    )
    fig.savefig(OUT / "neural_control.png", dpi=150)


if __name__ == "__main__":
    torch.set_num_threads(1)
    root = Path(sys.argv[1])
    detector = train_detector(movies(track(np.load(root / "iq10.npy")), 320, 630))
    event = fit(root, detector)
    run(root, detector, event, *teachers(root, detector, event))
