"""Train without simulated identities. Evaluate on new scenes and phase sources."""

from pathlib import Path
import sys, json
import numpy as np
import torch
import matplotlib.pyplot as plt
from .association_bridge import OUT, interval


def marginals(h, w=None):
    a = torch.nn.functional.one_hot(h, 8).float()
    if w is None:
        return a.mean(2)
    return (a * w[:, None, :, None, None]).sum(2)


def predict(h, x, net):
    w = net(x).squeeze(-1).softmax(1)
    return marginals(h, w), 1 / w.square().sum(-1)


def loss(p, q, v):
    d = (p - q).square().sum(-1)
    return ((d * v).sum((1, 2)) / v.sum((1, 2)) + d[:, -1].mean(1)).mean() / 2


def train(a):
    torch.manual_seed(28)
    net = torch.nn.Sequential(
        torch.nn.Linear(3, 12), torch.nn.Tanh(), torch.nn.Linear(12, 1)
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.025)
    teacher = marginals(a[8][:, :, 24:])
    for _ in range(100):
        p, _ = predict(a[1][:, :, :24], a["x"], net)
        L = loss(p, teacher, a["visible"])
        opt.zero_grad()
        L.backward()
        opt.step()
    return net.eval()


def stats(p, q, ids, vis):
    z = p[:, -1]
    target = ids[:, -1]
    acc = (z.argmax(-1) == target).float()
    c = z.max(-1).values
    ece = sum(
        abs(((acc - c) * ((10 * c).long().clamp_max(9) == i)).mean()) for i in range(10)
    )
    brier = (z - torch.nn.functional.one_hot(target, 8)).square().sum(-1)
    tv = 0.5 * abs(p - q).sum(-1)
    byscene = torch.stack([acc.mean(1), brier.mean(1), tv[:, -1].mean(1)], 1).numpy()
    return (
        dict(
            accuracy=acc.mean().item(),
            brier=brier.mean().item(),
            confidence=c.mean().item(),
            ece=ece.item(),
            endpoint_tv=tv[:, -1].mean().item(),
            visible_tv=((tv * vis).sum() / vis.sum()).item(),
        ),
        byscene,
    )


def main(folder, stress=False):
    def load(mice):
        blocks = [torch.load(folder / f"bank{i}.pt", weights_only=True) for i in mice]
        return {
            k: torch.cat([b[k] for b in blocks])
            for k in [1, 2, 4, 8, "truth", "visible", "x"]
        }

    net = train(load([10, 11, 12]))
    b = load([17, 18, 19] if stress else [14, 15, 16])
    stem = "distill_stress" if stress else "distill"
    with torch.no_grad():
        student, ess = predict(b[1][:, :, :24], b["x"], net)
    q = marginals(b[8][:, :, 24:])
    runs = {str(i): marginals(b[i][:, :, :24]) for i in [1, 2, 4, 8]}
    runs["Student"] = student
    report = {
        "scenes": 72,
        "chains_per_bank": 24,
        "mean_ess": ess.mean().item(),
        "weights": {k: v.tolist() for k, v in net.state_dict().items()},
        "metrics": {},
    }
    for name, p in runs.items():
        row, s = stats(p, q, b["truth"], b["visible"])
        if name == "1":
            base = s
        row["delta_vs_one_95_accuracy_brier_tv"] = interval(s, base)
        report["metrics"][name] = row
        print(name, row)
    report["metrics"]["Reference"] = stats(q, q, b["truth"], b["visible"])[0]
    (OUT / (stem + ".json")).write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    if stress:
        return
    fig, axs = plt.subplots(1, 3, figsize=(11, 3.4), layout="constrained")
    labels = ["1", "Student", "2", "4", "8"]
    for ax, key, title in zip(
        axs,
        ["endpoint_tv", "brier", "ece"],
        [
            "A   Distance to independent bank",
            "B   Final Brier score",
            "C   Calibration error (10 bins)",
        ],
    ):
        vals = [report["metrics"][i][key] for i in labels]
        bars = ax.bar(
            labels, vals, color=["#8da1b5", "#ce6a33", "#407e85", "#307078", "#195463"]
        )
        ax.bar_label(bars, fmt="%.3f", fontsize=9)
        ax.set_ylim(0, max(vals) * 1.22)
        ax.set_xlabel("Sweep pairs   /   Student uses one")
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_title(title, fontsize=11)
    fig.savefig(OUT / "distill.png", dpi=175)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
    main(Path(sys.argv[1]), True)
