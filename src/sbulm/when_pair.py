"""Learn exchange rates and a permutation-invariant clock for association cuts."""

import json, sys, time
from pathlib import Path
import numpy as np
import torch
from .tempered_cut import batch, OUT, tl, Bridge
from .mode_report import summarize, interval
from .mode_start import map_move

BUDGET = 5.0
TAGS = ["Triple", "NewPair", "Random", "Clock", "MAP"]


def features(m):
    # Sorting before the reductions makes these functions of the unordered
    # prefix set, even in floating point. Columns are fixed suffix slots.
    p = m.softmax(-1).sort(1).values
    mass = p.sum(1)
    q = p / mass.clamp_min(1e-30)[:, None]
    ambiguity = 1 - q.square().sum(1)
    gap = p[:, -1] - p[:, -2]
    return torch.stack(
        [
            ambiguity.mean(1),
            ambiguity.amax(1),
            gap.amin(1),
            (1 - mass).abs().mean(1),
            p[:, -1].amin(1),
            p[:, -2].amax(1),
            (1 - p.square().sum(1)).mean(1),
        ],
        1,
    )


def fit(folder, old):
    data = []
    rng = torch.Generator().manual_seed(350)
    for mouse in (10, 11, 12):
        y, v, _, h, par = batch(folder, mouse, 100100, old)
        tl.sweep(y, v, h, par, rng, False, old, data)
    x = torch.cat(data)
    # Optimize pair choice by integrating over all MH outcomes on training cuts.
    # Upward jumps earn a bounded bonus to account for nonequilibrium starts.
    w = old.float().clone().requires_grad_()
    opt = torch.optim.Adam([w], lr=0.04)
    for _ in range(140):
        s = x[torch.randint(len(x), (32,), generator=rng)]
        objective = (
            (tl.accepted(s, w) * (1 + torch.tanh(tl.gains(s).relu() / 6))).sum(1).mean()
        )
        opt.zero_grad()
        (-objective + 0.0005 * w.square().sum()).backward()
        opt.step()
    w = w.detach().double()
    a = []
    b = []
    for s in x.double().split(1024):
        h = torch.arange(16).expand(len(s), 16)
        a.append(features(s))
        rewards = []
        for _ in range(3):
            z, _ = Bridge()(s, h, rng, w)
            rewards.append((z != h).double().sum(1))
        b.append(torch.stack(rewards).mean(0))
    a, b = torch.cat(a), torch.cat(b)
    mu = a.mean(0)
    sd = a.std(0).clamp_min(1e-6)
    design = (a - mu) / sd
    coef = torch.linalg.solve(
        design.T @ design + 10 * torch.eye(a.size(1)), design.T @ (b - b.mean())
    )
    score = design @ coef
    threshold = score.median()
    return dict(
        n=len(x),
        pair=w.tolist(),
        mean=mu.tolist(),
        sd=sd.tolist(),
        coef=coef.tolist(),
        threshold=float(threshold),
        train_hamming=[
            float(b[score <= threshold].mean()),
            float(b[score > threshold].mean()),
        ],
    )


def prob(m, policy):
    mu, sd, w, c = policy
    return 0.1 + 0.9 * (((features(m) - mu) / sd @ w) > c).to(m.dtype)


def policy(fit):
    return [
        torch.tensor(fit[k], dtype=torch.double)
        for k in ("mean", "sd", "coef", "threshold")
    ]


class Clock:
    def __init__(self, sched):
        self.sched = sched
        self.bridge = Bridge()
        self.active = 0

    def __call__(self, m, h, rng, w):
        rate = 0.55 if self.sched is None else prob(m, self.sched)
        idx = torch.where(torch.rand(len(m), generator=rng, dtype=m.dtype) < rate)[0]
        self.active += len(idx)
        out = h.clone()
        if not len(idx):
            return out, 0
        out[idx], num = self.bridge(m[idx], h[idx], rng, w)
        return out, num


def simulate(folder, i, old, fit):
    y, v, truth, h, par = batch(folder, i, 101100, old)
    row = dict(truth=truth, start=h[:, -1].clone())
    for name in TAGS[i % 5 :] + TAGS[: i % 5]:
        step = {
            "Triple": Bridge(),
            "NewPair": Bridge(),
            "Clock": Clock(policy(fit)),
            "Random": Clock(None),
            "MAP": map_move,
        }[name]
        w = old if name == "Triple" else torch.tensor(fit["pair"], dtype=torch.double)
        rng = torch.Generator().manual_seed(101500 + i)
        z = h
        elapsed = count = 0
        row[name] = []
        for j in range(32):
            start = time.process_time()
            z, n = tl.sweep(y, v, z, par, rng, bool(j % 2), w, step=step)
            elapsed += time.process_time() - start
            count += n
            cuts = (j + 1) * 127 * 144
            row[name].append(
                (elapsed, z[:, -1].clone(), count, getattr(step, "active", cuts))
            )
            if elapsed > BUDGET and j >= 2:
                break
        assert elapsed > BUDGET
        print(i, name, j + 1, round(elapsed, 2), flush=True)
    torch.save(row, folder / f"clock{i}.pt")


def report(folder, fit):
    rows = [
        torch.load(folder / f"clock{i}.pt", weights_only=True) for i in range(14, 20)
    ]
    y = torch.cat([r["truth"] for r in rows])
    out = dict(
        training=fit,
        initial=summarize(torch.cat([r["start"] for r in rows]), y),
        budget=BUDGET,
    )
    for k in ["three", "timed"]:
        block = {}
        for tag in TAGS:
            counts = [
                3 if k == "three" else sum(t[0] <= BUDGET for t in r[tag]) for r in rows
            ]
            assert min(counts) > 0
            t, h, n, a = zip(*(r[tag][j - 1] for r, j in zip(rows, counts)))
            block[tag] = dict(
                **summarize(torch.cat(h), y),
                passes=counts,
                cpu=list(t),
                active=sum(a) / (sum(counts) * 127 * 144),
                changes=sum(n),
                changes_per_s=sum(n) / sum(t),
            )
        for tag, stats in block.items():
            stats["clock_minus_method_95"] = interval(
                np.array(block["Clock"]["scene_brier"]), np.array(stats["scene_brier"])
            )
            print(
                k,
                tag,
                {k: v for k, v in stats.items() if k not in ["scene_brier", "cpu"]},
            )
        out[k] = block
    (OUT / "when_pair.json").write_text(json.dumps(out, indent=2))
    plot(out)
    return out


def plot(out):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 3, figsize=(11.6, 3.8), layout="constrained")
    names = ["Triple", "Refit", "Random", "Learned timing", "MAP"]
    colors = ["#335678", "#457ea8", "#d08a47", "#008273", "#825888"]
    for i, (tag, c) in enumerate(zip(TAGS, colors)):
        r = out["three"][tag]
        ax[0].barh(i, r["active"] * 100, color=c)
        ax[1].barh(i, r["changes_per_s"], color=c)
        x, y = r["brier"], out["timed"][tag]["brier"]
        ax[2].plot([x, y], [i, i], color=c)
        ax[2].plot(x, i, "o", mfc="white", mec=c)
        ax[2].plot(y, i, "x", color=c)
    for a, title, label in zip(
        ax,
        ["A   Attempted cuts", "B   Net changes", "C   Endpoint identity"],
        [
            "Active cuts (%)",
            "Changed cuts per CPU second",
            "Brier score (lower is better)",
        ],
    ):
        a.set(yticks=range(5), yticklabels=names if a is ax[0] else [], xlabel=label)
        a.invert_yaxis()
        a.spines[["top", "right"]].set_visible(False)
        a.set_title(title, loc="left", weight="bold", fontsize=11)
    ax[2].plot([], [], "o", mfc="white", mec="black", label="3 passes")
    ax[2].plot([], [], "x", color="black", label="5 s")
    ax[2].legend(frameon=False, loc="lower right", fontsize=8)
    fig.savefig(OUT / "when_pair.png", dpi=165)


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    assert torch.get_num_threads() == 1
    old = torch.tensor(
        json.loads((OUT / "cycles.json").read_text())["pair_weights"],
        dtype=torch.double,
    )
    model = folder / "when.json"
    if not model.exists():
        model.write_text(json.dumps(fit(folder, old)))
    f = json.loads(model.read_text())
    print(f, flush=True)
    for i in range(14, 20):
        if not (folder / f"clock{i}.pt").exists():
            simulate(folder, i, old, f)
    report(folder, f)
