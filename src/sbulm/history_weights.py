"""Learn a consensus temperature while keeping every trajectory jointly feasible."""

from pathlib import Path
import json, sys
import numpy as np
import torch
from .learned_sweep import OUT, N, paths, phases, simulate, correct, interval

GRID = [0, 1, 2, 4, 8, 16, 32, 64, 128]


def affinity(h, vis):
    # Mean agreement with the empirical association probabilities on visible rows.
    votes = torch.nn.functional.one_hot(h, N).float().mean(2)
    a = votes.gather(-1, h.transpose(2, 3)).transpose(2, 3)
    return (a * vis[:, :, None, :]).sum((1, 3)) / vis.sum((1, 2))[:, None]


def posterior(hist, consensus, beta):
    # One weight for an entire history. No independent relabeling at each frame.
    weight = (beta * consensus).softmax(1)
    p = torch.zeros((*hist.shape[:2], N, N))
    p.scatter_add_(
        3,
        hist.transpose(2, 3),
        weight[:, None, None, :].expand_as(hist.transpose(2, 3)),
    )
    return p, weight


def evaluate(hist, vis, ids, consensus, beta):
    p, w = posterior(hist, consensus, beta)
    loss = (p - torch.nn.functional.one_hot(ids, N)).square().sum(-1)
    acc = (p.argmax(-1) == ids).float()
    scores = torch.stack([acc[:, -1].mean(-1), loss[:, -1].mean(-1)], 1).numpy()
    return (
        dict(
            accuracy=float(scores[:, 0].mean()),
            brier=float(scores[:, 1].mean()),
            visible_brier=loss[:, 1:][vis[:, 1:]].mean().item(),
            confidence=p[:, -1].amax(-1).mean().item(),
            mean_ess=(1 / w.square().sum(1)).mean().item(),
        ),
        scores,
    )


def main(folder):
    ref = json.loads((OUT / "learned_sweep.json").read_text())
    w = torch.Tensor(ref["weights"])
    theta = torch.Tensor(
        json.loads((OUT / "returns.json").read_text())["coefficients"]["Bridge IQ"]
    )
    report = {"scenes_per_source": 32, "evaluation": {}}
    for m in (10, 14, 15, 16):
        iq = phases(np.load(folder / f"iq{m}.npy"), 3)[0]
        obs, vis, ids = simulate(26700 + m, 32, 128, iq)
        h = correct(obs, vis, paths(obs, vis, theta, seed=815 + m), w)
        cons = affinity(h, vis)
        if m == 10:
            values = [evaluate(h, vis, ids, cons, b)[0]["brier"] for b in GRID]
            beta = GRID[np.argmin(values)]
            report.update(beta=beta, grid=GRID, training_brier=values)
            print(beta, values, flush=True)
        else:
            base, a = evaluate(h, vis, ids, cons, 0)
            tuned, b = evaluate(h, vis, ids, cons, beta)
            row = dict(
                uniform=base, weighted=tuned, accuracy_brier_delta95=interval(b, a)
            )
            report["evaluation"][m] = row
            print(m, row, flush=True)
    (OUT / "history_weights.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
