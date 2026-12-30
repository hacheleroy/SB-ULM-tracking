"""Learn association logits through differentiable persistence on a temporal DAG."""

import numpy as np
import torch
from . import propose_links as pl
from .cover_chain import rev, first

H = (4, 8, 16)


def transition(score, src, n):
    v = score.exp()
    den = v.new_ones(n).index_add(0, src, v)
    return v / den[src], den.log().sum()


def propagate(n, groups, prob, steps=16):
    # Includes skipped frames. Each arc contributes only if it does not
    # overshoot the requested horizon. Missing mass is termination or overshoot.
    prev = [prob.new_ones(n)]
    for h in range(1, steps + 1):
        now = prob.new_zeros(n)
        for gap, (src, dst, ix) in enumerate(groups[:h], 1):
            now.index_add_(0, src, prob[ix] * prev[h - gap][dst])
        prev.append(now)
    return prev


def net():
    return torch.nn.Sequential(
        torch.nn.Linear(23, 24), torch.nn.SiLU(), torch.nn.Linear(24, 1)
    )


def fit(z, ids, joint, epochs=110):
    torch.manual_seed(1201)
    model = net()
    opt = torch.optim.AdamW(model.parameters(), lr=0.035, weight_decay=0.035)
    x = torch.tensor(z.x, dtype=torch.float32)
    n = len(z.time)
    hit = torch.as_tensor(first(ids)[z.i] == z.j)
    lab = np.concatenate(ids)
    same = torch.as_tensor((lab[z.i] >= 0) & (lab[z.i] == lab[z.j]))
    lag = torch.as_tensor(z.lag)
    contexts = []
    for source, target, sign in [(z.i, z.j, 1), (z.j, z.i, -1)]:
        a, b = map(torch.as_tensor, (source, target))
        groups = [
            (a[ix], b[ix], ix) for ix in [torch.where(lag == v)[0] for v in range(1, 5)]
        ]
        truth = {}
        for h in H:
            valid = (z.time + sign * h >= 0) & (z.time + sign * h < len(ids))
            y = np.concatenate(
                [
                    (
                        (idx >= 0) & np.isin(idx, ids[t + sign * h])
                        if 0 <= t + sign * h < len(ids)
                        else np.zeros(len(idx), bool)
                    )
                    for t, idx in enumerate(ids)
                ]
            )
            truth[h] = (torch.as_tensor(valid), torch.as_tensor(y, dtype=torch.float32))
        contexts.append((a, groups, truth))
    for _ in range(epochs):
        s = model(x).flatten().clamp(-15, 15)
        loss = 0.0
        for a, groups, truth in contexts:
            p, ln = transition(s, a, n)
            loss = loss + (ln - s[hit].sum()) / n
            if joint:
                mass = propagate(n, groups, p)
                clean = propagate(n, groups, p * same)
                for h, (mask, y) in truth.items():
                    brier = (mass[h][mask] - y[mask]).square().mean()
                    soft_f1 = (
                        2
                        * clean[h][mask].sum()
                        / (mass[h][mask].sum() + y.sum() + 1e-6)
                    )
                    loss = loss + (brier - soft_f1) / len(H)
        opt.zero_grad()
        loss.backward()
        opt.step()
    return {key: v.detach().tolist() for key, v in model.state_dict().items()}


@torch.no_grad()
def predict(z, params):
    model = net()
    model.load_state_dict({k: torch.tensor(v) for k, v in params.items()})
    s = (
        torch.cat(
            [
                model(x).flatten()
                for x in torch.as_tensor(z.x, dtype=torch.float32).split(32768)
            ]
        )
        .clamp(-15, 15)
        .double()
    )
    p, _ = transition(s, torch.as_tensor(z.i), len(z.time))
    q, _ = transition(s, torch.as_tensor(z.j), len(z.time))
    return torch.sqrt(p * q).numpy()


def budget(z, p):
    return pl.choose(np.where(z.old, 2.0, p), min(len(p), 2 * int(z.old.sum())))


def tune(z, ids, gt, p, solver):
    idx = budget(z, p)
    trials = []
    for cut in (0.0, 0.005, 0.01, 0.025, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5):
        q = pl.decode(z, p, idx, cut, solver)
        m = rev.combine([rev.metrics(vars(z), q, ids, gt)])
        trials.append([np.mean([m[str(h)]["f1"] for h in H]), cut])
    return max(trials)[1], trials


def train(data, solver):
    z, _, ids, gt = data
    out = {}
    for mode in ("local", "joint"):
        params = fit(z, ids, mode == "joint")
        p = predict(z, params)
        cut, trials = tune(z, ids, gt, p, solver)
        out[mode] = dict(weights=params, cut=cut, trials=trials)
    return out


def assess(data, models, solver):
    z, g, ids, gt = data
    q = {"physical": g["physical"], "revision": g["revision"]}
    res = {}
    for mode, m in models.items():
        p = predict(z, m["weights"])
        keep = budget(z, p)
        q[mode] = pl.decode(z, p, keep, m["cut"], solver)
        q[mode + "_no_penalty"] = pl.decode(z, p, keep, 0.0, solver)
        q[mode + "_old_no_penalty"] = pl.decode(
            z, p, np.flatnonzero(z.old), 0.0, solver
        )
        if mode == "joint":
            q["old_only"] = pl.decode(z, p, np.flatnonzero(z.old), m["cut"], solver)
            q["matched_cut"] = pl.decode(z, p, keep, models["local"]["cut"], solver)
        y = first(ids)
        accepted = q[mode][z.i] == z.j
        novel = accepted & ~z.old
        same = y[z.i] == z.j
        res[mode] = [
            int((y >= 0).sum()),
            len(keep),
            int(same[keep].sum()),
            int(accepted.sum()),
            int(novel.sum()),
            int((novel & same).sum()),
        ]
    return (
        dict(
            stats={k: rev.metrics(vars(z), v, ids, gt) for k, v in q.items()},
            coverage=res,
        ),
        q["joint"],
        p,
    )


def combine(models, rows):
    return dict(
        models=models,
        blocks=rows,
        metrics={
            k: rev.combine([r["stats"][k] for r in rows]) for k in rows[0]["stats"]
        },
        counts={
            k: np.sum([r["coverage"][k] for r in rows], 0).tolist() for k in models
        },
    )
