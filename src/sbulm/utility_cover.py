"""A joint law induced by random utilities and an exclusive optimizer."""

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from . import cover_process as cp, cover_scores as cs


def solve(n, i, j, utility, stop, centre, precision):
    """The c cheapest stop slots telescope to a quadratic count energy."""
    M = np.full((n, n * 2), -np.inf)
    M[i, j] = utility
    M[:, n:] = stop[:, None] - precision * (np.arange(n) + 0.5 - centre)
    _, v = linear_sum_assignment(M, maximize=True)
    return np.where(v < n, v, -1)


def count_features(g):
    t = g["start"]
    hist = np.bincount(t, minlength=48)
    # A gap spans >=1 empty frame between three-frame fragments.
    lower = np.convolve(hist, np.ones(4)).max()
    n = len(t)
    forced = [(np.bincount(g[k], minlength=n) == 0).sum() for k in ("i", "j")]
    return np.r_[1, n, lower, forced, np.bincount(t // 8, minlength=6), hist.std()]


def features(g):
    i, j = g["i"], g["j"]
    n = len(g["start"])
    a, _, b, _ = cp.features(g, np.arange(len(i)), np.full(len(i), -1))
    # Only symmetric transport messages. No 'later' or rank features.
    from .open_transport import project

    logits = 6.5 - np.log1p(g["motion"][:, :3]) @ np.array([0.8, 0.5, 1.8])
    edge, stop, birth = [
        x.numpy()
        for x in project(
            torch.tensor(logits), (torch.tensor(i), torch.tensor(j), n), steps=48
        )
    ]
    base = np.column_stack(
        [a, np.log(np.maximum(1.0e-8, np.column_stack([edge, stop[i], birth[j]])))]
    )
    stability = cp.reliability(g)
    return base, np.column_stack([base, b, stability[i, 5:], stability[j, 5]])


def prepare(rows):
    return [
        (g["i"], g["j"], y, k, count_features(g), *features(g), g["llr"])
        for g, y, k in rows
    ]


def train(rows, iq, epochs=26):
    torch.manual_seed(108)
    rng = np.random.default_rng(108)
    X = np.stack([r[4] for r in rows])
    w = np.linalg.solve(
        X.T @ X + 0.2 * np.eye(X.shape[1]),
        X.T @ np.array([sum(r[2] < 0) for r in rows]),
    )
    data = [torch.tensor(r[5 + int(iq)], dtype=torch.float32) for r in rows]
    v = torch.cat(data)
    net = cp.Expert(v.shape[1])
    net.mean.copy_(v.mean(0))
    net.sd.copy_(v.std(0).clamp_min(0.03))
    opt = torch.optim.AdamW(net.parameters(), lr=0.008, weight_decay=0.02)
    for epoch in range(epochs):
        for batch in np.array_split(rng.permutation(len(rows)), 24):
            score = net(torch.cat([data[m] for m in batch]))
            # Sample gradient of the expected perturbed max minus labelled
            # utility. The derivative of a unique optimum is its indicator.
            grad = []
            cursor = 0
            raw = score.detach().numpy()
            for m in batch:
                i, j, y, _, f = rows[m][:5]
                s = raw[cursor : cursor + len(i)]
                cursor += len(i)
                z = solve(
                    len(y),
                    i,
                    j,
                    s + rng.gumbel(size=len(i)),
                    rng.gumbel(size=len(y)),
                    f @ w,
                    0.0,
                )
                grad.append((z[i] == j).astype("f") - (y[i] == j))
            opt.zero_grad()
            score.backward(
                torch.from_numpy(np.concatenate(grad))
                / sum(len(rows[m][2]) for m in batch)
            )
            opt.step()
    return net.eval(), w


@torch.no_grad()
def scores(row, models):
    return [
        net(torch.tensor(row[5 + h], dtype=torch.float32)).numpy().astype(float)
        for h, (net, _) in enumerate(models)
    ]


def sample(row, s, w, precision, seed, draws=32):
    i, j, _, _, f = row[:5]
    n = int(f[1])
    rng = np.random.default_rng(seed)
    return np.stack(
        [
            solve(
                n,
                i,
                j,
                s + rng.gumbel(size=len(i)),
                rng.gumbel(size=n),
                f @ w,
                precision,
            )
            for _ in range(draws)
        ]
    )


def measure(q, y):
    d = cs.evaluate(q, y)
    c = (q < 0).sum(1)
    d.update(
        count_exact=float((c == (y < 0).sum()).mean()),
        count_bias=float(c.mean() - (y < 0).sum()),
    )
    return d


def tune(dev, models):
    opts = [
        (a, b, c)
        for a in (0.0, 0.5, 1.0)
        for b in (0.0, 0.5, 2.0, 0.025, 0.05, 0.1, 0.2)
        for c in (0.0, 2.0, 6.0)
        if c == 0 or b in (0.0, 0.5, 2.0)
    ]
    sample_rows = [(r, scores(r, models)) for r in dev]
    grid = []
    for a, b, c in opts:
        vals = []
        for idx, (r, (m, u)) in enumerate(sample_rows):
            q = sample(
                r, (1 - a) * m + a * u + b * r[-1], models[0][1], c, 108000 + idx, 8
            )
            d = measure(q, r[2])
            vals.append([d["joint"], d["two"], d["count_mae"]])
        joint, two, count = np.mean(vals, 0)
        grid.append(
            dict(
                iq=a,
                echo=b,
                precision=c,
                joint=joint,
                two=two,
                count=count,
                objective=joint + two + 0.1 * count,
            )
        )
    return grid


def evaluate(rows, models, grid, code):
    best = min(grid, key=lambda t: t["objective"])
    a, b, c = [best[k] for k in ("iq", "echo", "precision")]
    result = {}
    for idx, r in enumerate(rows):
        m, u = scores(r, models)
        s = m * (1 - a) + a * u
        llr = r[-1]
        perm = np.random.default_rng(109000 + idx).permutation(llr)
        methods = dict(
            motion=(m, c),
            iq=(u, c),
            free=(s, 0.0),
            count=(s, c),
            echo=(s + b * llr, c),
            permuted=(s + b * perm, c),
            unit=(s + llr, c),
            penalty=(m, 2.0),
            tempered=(m + 0.1 * llr, 0.0),
            shuffled=(m + 0.1 * perm, 0.0),
        )
        tmp = {}
        for key, (utility, penalty) in methods.items():
            q = sample(
                r,
                utility,
                models[0][1],
                penalty,
                1080000 + 1000 * code + 64 * int(r[3]) + idx % 64,
            )
            tmp[key] = measure(q, r[2])
        result.setdefault(str(r[3]), []).append(tmp)
    return {
        k: {
            name: {key: np.mean([r[name][key] for r in v]) for key in fields}
            for name, fields in v[0].items()
        }
        for k, v in result.items()
    }


def check_order(rows, models):
    rng = np.random.default_rng(110)
    changes = 0
    for g, y, k in rows:
        n = len(g["start"])
        e = rng.permutation(len(g["i"]))
        p = rng.permutation(n)
        inv = p.argsort()
        h = {
            key: x[p] if key in ("start", "pos", "coef", "variance") else x[e]
            for key, x in g.items()
        }
        h["i"], h["j"] = inv[g["i"][e]], inv[g["j"][e]]
        a, b = prepare([(g, y, k), (h, np.full(n, -1), k)])
        z = rng.gumbel(size=len(e))
        stop = rng.gumbel(size=n)
        for x, w in zip(scores(a, models), scores(b, models)):
            q = solve(n, g["i"], g["j"], x + z, stop, 0.0, 0.0)
            u = solve(n, h["i"], h["j"], w + z[e], stop[p], 0.0, 0.0)
            changes += int(np.any(np.where(u >= 0, p[u], -1) != q[p]))
    return dict(compared=2 * len(rows), changed=changes)
