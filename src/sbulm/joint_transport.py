"""Joint distillation of an initializer and a block kernel, with a bias audit."""

import sys, json, time, tempfile
from pathlib import Path
import numpy as np
import torch
from torch import nn
import matplotlib.pyplot as plt
from .discrete_redraw import (
    OUT,
    design,
    network,
    logits,
    transport,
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
)

STEPS = [0, 1, 2, 3, 4, 8, 16]
M = 112
REPEATS = 8


def context(z, t):
    d = design(z, t)
    j, base, x = d
    block = torch.zeros_like(x)
    n = len(z)
    # Backward competition within each fixed 8-source block. All features
    # are graph-only, so the exact forward and reverse masks suffice.
    for i in reversed(range(n)):
        if i == n - 1 or (i + 1) % 8 == 0:
            free = np.ones(n + 1)
        keep = np.isfinite(base[i])
        k = j[i, keep]
        f = free[k]
        p = np.exp(base[i, keep]) * f
        p /= p.sum()
        block[i, keep] = x[i, keep]
        block[i, keep, 1] = torch.Tensor(np.log(f.clip(1e-14)) / 5)
        block[i, keep, 2] = torch.Tensor(p)
        block[i, keep, 4] = float(p.max())
        block[i, keep, 5] = float(p[-1])
        free[k[:-1]] *= 1 - p[:-1]
    return d, block


def shared():
    return nn.Sequential(
        nn.Linear(7, 24), nn.SiLU(), nn.Linear(24, 16), nn.SiLU(), nn.Linear(16, 2)
    )


def predict(model, x, task):
    return model(x)[..., task] + 5 * x[..., 1]


def masks(covers, i, j):
    n = covers.shape[1]
    owner = np.full((len(i), n + 1), n)
    owner[np.arange(len(i))[:, None], covers] = np.arange(n)
    owner[:, n] = n
    who = owner[np.arange(len(i))[:, None], j]
    return who >= i[:, None], (who == n) | (
        (who >= i[:, None]) & (who < ((i // 8 + 1) * 8)[:, None])
    )


def train(records):
    torch.manual_seed(78)
    r = np.random.default_rng(78)
    model = shared()
    opt = torch.optim.AdamW(model.parameters(), lr=0.009)
    hist = []
    for step in range(600):
        (j, b, x), h, s, w = records[step % len(records)]
        v = s[r.choice(len(s), 256, p=w)]
        i = r.integers(len(j), size=len(v))
        target = torch.tensor((j[i] == v[np.arange(len(v)), i, None]).argmax(1))
        losses = []
        for task, (vis, feat) in enumerate(zip(masks(v, i, j[i]), [x, h])):
            a = torch.Tensor(np.where(vis, b[i], -np.inf)) + predict(
                model, feat[i], task
            )
            losses.append(nn.functional.cross_entropy(a, target))
        opt.zero_grad()
        sum(losses).backward()
        opt.step()
        if step % 25 == 0:
            hist.append([step, *[float(y.detach()) for y in losses]])
    return model.eval(), hist


def teacher(root, detector, event, net, selector):
    cv = load_net()
    records = []
    with tempfile.TemporaryDirectory() as folder:
        fn = compile_control(folder)
        for k, case in measured(root, 10, detector):
            z = matrix(encode(event, case)[0])
            t = case[1][0].astype(int)
            ids, x = inputs(z, t)
            d, h = context(z, t)
            for r in range(4):
                s = sample(
                    net, selector, z, mode(z), 1000000 + 100 * k + 20 + r, 1, 14336, 128
                )
                v = terms(fn, z, s, t)[:, ids[0], ids[1]]
                y = v[0] + (coefficients(cv, x, False).detach().numpy() * v[1:].T).sum(
                    1
                )
                w = reconcile(s, t, ids, v[0], y)[1]
                records.append((d, h, s, w))
    return train(records)


def audit(a, refs, n):
    # The cross product of discrepancies from independent references
    # removes their variance. Subtract the sampling variance of the mean.
    a = np.asarray(a)
    mu = a.mean(0)
    var = a.var(0, ddof=1).sum() / n
    bias2 = (mu - refs[0]) @ (mu - refs[1]) / n - var / len(a)
    return dict(
        bias2=float(bias2),
        variance=float(var),
        mse=float(((a - np.mean(refs, 0)) ** 2).sum() / n / len(a)),
        floor=float(np.sum((refs[0] - refs[1]) ** 2) / (4 * n)),
    )


def run(root, detector, event, net, rows):
    selector = learn([r for r in rows if r[0] == 10])
    joint, hist = teacher(root, detector, event, net, selector)
    old = network()
    old.load_state_dict(
        {
            k: torch.tensor(w)
            for k, w in json.loads((OUT / "discrete_redraw.json").read_text())[
                "weights"
            ].items()
        }
    )
    result = []
    clock = lambda: time.process_time() * 1000
    for mouse in [11, 12]:
        for k, case in measured(root, mouse, detector):
            z = matrix(encode(event, case)[0])
            t = case[1][0].astype(int)
            n = len(z)
            ids = np.where(t[None, :] - t[:, None] >= 8)
            seed = mouse * 100000 + k * 100
            refs = []
            for j, initial in enumerate([mode(z), np.full(n, n)]):
                chain = sample(
                    net, selector, z, initial, seed + j, j, 524288, 256, 131072
                )
                refs.append(incidence(chain, t, ids).mean(0))
            obj = dict(mouse=mouse, tile=k)
            for tag in ["Frozen", "Joint"]:
                start = clock()
                with torch.no_grad():
                    if tag == "Joint":
                        d, h = context(z, t)
                        init = d[1] + predict(joint, d[2], 0).numpy()
                        kernel = d[1] + predict(joint, h, 1).numpy()
                    else:
                        d = design(z, t)
                        init = kernel = d[1] + logits(old, d[2]).numpy()
                setup = clock() - start
                store = {i: [] for i in STEPS}
                times = {i: [] for i in STEPS}
                moves = {i: np.zeros(3, int) for i in STEPS}
                for r in range(REPEATS):
                    rng = np.random.default_rng(seed + 770 + r)
                    tick = clock()
                    state, _ = transport(d, init, np.full((M, n), n), n, rng, False)
                    elapsed = setup + clock() - tick
                    total = np.zeros(3, int)
                    for i in range(max(STEPS) + 1):
                        if i:
                            tick = clock()
                            state, info = transport(d, kernel, state, 8, rng)
                            elapsed += clock() - tick
                            total += info
                        if i in STEPS:
                            tick = clock()
                            p = incidence(state, t, ids).mean(0)
                            times[i].append(elapsed + clock() - tick)
                            moves[i] += total
                            store[i].append(p)
                obj[tag] = [
                    dict(
                        sweeps=i,
                        cpu=times[i],
                        moves=moves[i].tolist(),
                        **audit(store[i], refs, n)
                    )
                    for i in STEPS
                ]
            print(mouse, k, [round(x["bias2"], 5) for x in obj["Joint"]], flush=True)
            result.append(obj)
    out = dict(
        rows=result,
        history=hist,
        weights={k: v.tolist() for k, v in joint.state_dict().items()},
    )
    (OUT / "joint_transport.json").write_text(json.dumps(out, allow_nan=False))
    plot(result)


def plot(rows):
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.8), layout="constrained")
    for tag, c in [("Frozen", "#697794"), ("Joint", "#00796a")]:
        u = [r[tag] for r in rows]
        ms = np.median([[v["cpu"] for v in x] for x in u], axis=(0, 2))
        for b, key, title in zip(
            ax,
            ["bias2", "variance", "mse"],
            ["Estimated squared bias", "Repeat variance", "Error vs reference mean"],
        ):
            y = np.mean([[v[key] for v in x] for x in u], 0)
            b.plot(ms, y, "o-", color=c, label=tag)
            b.set(xlabel="Median CPU (ms)", title=title)
            b.set_ylim(bottom=min(0, b.get_ylim()[0]))
            b.spines[["top", "right"]].set_visible(False)
    fig.legend(
        *ax[0].get_legend_handles_labels(),
        loc="outside lower center",
        ncol=2,
        frameon=False
    )
    fig.savefig(OUT / "joint_transport.png", dpi=150)


if __name__ == "__main__":
    torch.set_num_threads(1)
    root = Path(sys.argv[1])
    detector = train_detector(movies(track(np.load(root / "iq10.npy")), 320, 630))
    event = fit(root, detector)
    run(root, detector, event, *teachers(root, detector, event))
