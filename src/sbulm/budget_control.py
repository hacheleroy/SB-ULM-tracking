"""Joint distillation and Gibbs controls under one CPU deadline per tile."""

import json, sys, tempfile, time
from pathlib import Path
import numpy as np
import torch
from torch import nn
import matplotlib.pyplot as plt
from .joint_transport import (
    OUT,
    context,
    predict,
    masks,
    compile_control,
    terms,
    inputs,
    sample,
    incidence,
    load_net,
    reconcile,
    coefficients,
    measured,
    learn,
    encode,
    matrix,
    mode,
    train_detector,
    movies,
    track,
    teachers,
    fit,
    transport,
    audit,
)

BUDGET = 150.0
DRAWS = 112
REPEATS = 8


class Joint(nn.Module):
    def __init__(self):
        super().__init__()
        self.link = nn.Linear(7, 24)
        self.pair = nn.Linear(8, 24)
        self.trunk = nn.Sequential(nn.SiLU(), nn.Linear(24, 16), nn.SiLU())
        self.proposal = nn.Linear(16, 2)
        self.control = nn.Linear(16, 2)

    def forward(self, x):
        return self.proposal(self.trunk(self.link(x)))

    def cv(self, x):
        return self.control(self.trunk(self.pair(x)))


def long_pairs(z, t):
    ids, x = inputs(z, t)
    far = t[ids[1]] - t[ids[0]] >= 8
    return tuple(i[far] for i in ids), x[far]


@torch.no_grad()
def training_noise(fn, model, z, t, d, h, rng):
    # Refit controls to the current proposal, without differentiating samples.
    ids, x = long_pairs(z, t)
    n = len(z)
    init = d[1] + predict(model, d[2], 0).numpy()
    kernel = d[1] + predict(model, h, 1).numpy()
    s, _ = transport(d, init, np.full((8 * 48, n), n), n, rng, False)
    for _ in range(4):
        s, _ = transport(d, kernel, s, 8, rng)
    v = torch.Tensor(
        np.stack([terms(fn, z, u, t)[:, ids[0], ids[1]].T for u in np.split(s, 8)], 1)
    )
    v -= v.mean(1, keepdim=True)
    mask = v.abs().sum((1, 2)) > 0
    return x[mask], v[mask]


def train(root, detector, event, net, selector, fn):
    cv = load_net()
    torch.manual_seed(79)
    model = Joint()
    opt = torch.optim.AdamW(model.parameters(), lr=0.009)
    rng = np.random.default_rng(79)
    records = []
    for k, case in measured(root, 10, detector):
        z = matrix(encode(event, case)[0])
        t = case[1][0].astype(int)
        ids, x = inputs(z, t)
        d, h = context(z, t)
        runs = []
        for r in range(4):
            s = sample(
                net, selector, z, mode(z), 1000000 + 100 * k + 20 + r, 1, 14336, 128
            )
            v = terms(fn, z, s, t)[:, ids[0], ids[1]]
            y = v[0] + (coefficients(cv, x, False).detach().numpy() * v[1:].T).sum(1)
            runs.append((s, reconcile(s, t, ids, v[0], y)[1]))
        records.append((z, t, d, h, runs))
    history = []
    for step in range(600):
        k = step % len(records)
        if step % 120 == 0:
            noise = [training_noise(fn, model, *r[:4], rng) for r in records]
        z, t, (j, b, x), h, runs = records[k]
        s, w = runs[(step // len(records)) % 4]
        v = s[rng.choice(len(s), 256, p=w)]
        i = rng.integers(len(j), size=len(v))
        target = torch.tensor((j[i] == v[np.arange(len(v)), i, None]).argmax(1))
        losses = []
        for task, (vis, feat) in enumerate(zip(masks(v, i, j[i]), [x, h])):
            a = torch.Tensor(np.where(vis, b[i], -np.inf)) + predict(
                model, feat[i], task
            )
            losses.append(nn.functional.cross_entropy(a, target))
        xx, u = noise[k]
        c = coefficients(model.cv, xx, False)
        est = u[:, :, 0] + (u[:, :, 1:] * c[:, None]).sum(2)
        loss = est.square().sum() / u[:, :, 0].square().sum().clamp_min(1e-8)
        opt.zero_grad()
        (sum(losses) + 0.12 * loss).backward()
        opt.step()
        if step % 24 == 0:
            history.append([step, *[float(a.detach()) for a in losses + [loss]]])
    return model.eval(), history


def bp(z, it=50):
    # Bipartite matching BP, then approximate path probabilities by products.
    n = len(z)
    i, j = np.where(np.isfinite(z[:, :n]))
    w = np.exp(z[i, j])
    b = np.ones(len(i))
    for _ in range(it):
        wb = w * b
        a = w / (1 + np.maximum(0, np.bincount(i, wb, minlength=n)[i] - wb))
        b = 1 / (1 + np.maximum(0, np.bincount(j, a, minlength=n)[j] - a))
    wb = w * b
    P = np.zeros((n, n))
    P[i, j] = wb / (1 + np.bincount(i, wb, minlength=n)[i])
    return np.linalg.inv(np.eye(n) - P)


def clock():
    return time.process_time_ns() / 1e6


@torch.no_grad()
def timed(fn, z, t, ids, model, seed, use):
    # Keep only results ready by the deadline, including setup and readout.
    start = clock()
    rng = np.random.default_rng(seed)
    n = len(t)
    d, h = context(z, t)
    init = d[1] + predict(model, d[2], 0).numpy()
    kernel = d[1] + predict(model, h, 1).numpy()
    if use:
        _, x = long_pairs(z, t)
        a = coefficients(model.cv, x, False).numpy()
    s, _ = transport(d, init, np.full((DRAWS, n), n), n, rng, False)
    last = None
    raw = cv = 0.0
    k = 0
    while True:
        if k:
            s, _ = transport(d, kernel, s, 8, rng)
        if use:
            v = terms(fn, z, s, t)[:, ids[0], ids[1]]
            p = v[0]
            q = p + (v[1:].T * a).sum(1)
        else:
            p = incidence(s, t, ids).mean(0)
            q = p
        # Online average of the states from sweep 4 onwards.
        count = max(1, k - 3)
        raw = raw + (p - raw) / count
        cv = cv + (q - cv) / count
        elapsed = clock() - start
        if elapsed > BUDGET:
            break
        last = (raw, cv, k, elapsed)
        k += 1
    if last is None:
        raise RuntimeError("No estimate completed within budget")
    return last


def run(root, detector, event, net, rows):
    selector = learn([r for r in rows if r[0] == 10])
    result = []
    with tempfile.TemporaryDirectory() as folder:
        fn = compile_control(folder)
        model, history = train(root, detector, event, net, selector, fn)
        for mouse in [11, 12]:
            for k, case in measured(root, mouse, detector):
                z = matrix(encode(event, case)[0])
                t = case[1][0].astype(int)
                n = len(z)
                ids = np.where(t[None, :] - t[:, None] >= 8)
                seed = mouse * 100000 + k * 100
                refs = [
                    incidence(
                        sample(
                            net, selector, z, initial, seed + j, j, 524288, 256, 131072
                        ),
                        t,
                        ids,
                    ).mean(0)
                    for j, initial in enumerate([mode(z), np.full(n, n)])
                ]
                out = dict(mouse=mouse, tile=k)
                draws = {tag: [] for tag in ["BP", "Raw", "Paired", "Control"]}
                stats = {"BP": [], "Raw": [], "Control": []}
                for r in range(REPEATS):
                    tick = clock()
                    p = bp(z)[ids]
                    elapsed = clock() - tick
                    assert elapsed <= BUDGET
                    draws["BP"].append(p)
                    stats["BP"].append([50, elapsed])
                    for use in (r % 2 == 0, r % 2 != 0):
                        p, q, sweeps, ms = timed(
                            fn, z, t, ids, model, seed + 9070 + r, use
                        )
                        tag = "Control" if use else "Raw"
                        stats[tag].append([sweeps, ms])
                        draws[tag].append(q)
                        if use:
                            draws["Paired"].append(p)
                for tag, a in draws.items():
                    a = np.asarray(a)
                    out[tag] = dict(
                        **audit(a, refs, n),
                        outside=int(((a < 0) | (a > 1)).sum()),
                        total=a.size
                    )
                out["timing"] = stats
                result.append(out)
                print(
                    mouse, k, [round(out[key]["mse"], 6) for key in draws], flush=True
                )
    obj = dict(
        budget=BUDGET,
        rows=result,
        history=history,
        weights={k: v.tolist() for k, v in model.state_dict().items()},
    )
    (OUT / "budget_control.json").write_text(json.dumps(obj, allow_nan=False))
    plot(result)


def plot(rows):
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.8), layout="constrained")
    names = ["BP", "Raw", "Paired", "Control"]
    for b, key, title in zip(
        ax,
        ["mse", "variance", "bias2"],
        ["Error vs reference mean", "Variance across runs", "Estimated squared bias"],
    ):
        y = np.array([[r[k][key] for r in rows] for k in names])
        b.bar(names, y.mean(1), color=["#93618a", "#607b9c", "#be804a", "#087765"])
        b.set_title(title)
        b.spines[["right", "top"]].set_visible(False)
    fig.savefig(OUT / "budget_control.png", dpi=150)


if __name__ == "__main__":
    torch.set_num_threads(1)
    root = Path(sys.argv[1])
    detector = train_detector(movies(track(np.load(root / "iq10.npy")), 320, 630))
    event = fit(root, detector)
    run(root, detector, event, *teachers(root, detector, event))
