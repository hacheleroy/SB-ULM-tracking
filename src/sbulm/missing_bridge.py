"""Learn a Gaussian trajectory bridge and integrate missing positions at re-entry."""

import json, tempfile
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
import matplotlib.pyplot as plt
import torch
from .gap_budget import simulate, hide, complete, logits
from .crowd_transport import OUT, model, correct, sample, paths, compile_sampler


def learn():
    # Reorder only training trajectories using simulated labels.
    xs = []
    for n in (8, 16):
        for j in range(32):
            y, ids = simulate(n, 128, 70000 + 100 * n + j)
            xs.append(
                y[np.arange(len(y))[:, None], ids.argsort(1)]
                .transpose(1, 2, 0)
                .reshape(-1, len(y))
            )
    x = np.concatenate(xs)
    X = np.stack([x[:, 1:-1], x[:, :-2]], -1).reshape(-1, 2)
    target = x[:, 2:].ravel()
    a, b = np.linalg.lstsq(X, target, rcond=None)[0]
    return np.array([a, b, np.std(X @ [a, b] - target)])


def future(params, d):
    # Future positions 1,...,d+2 conditional on positions 0 and -1.
    a, b, s = params
    D = np.eye(d + 2) - a * np.eye(d + 2, k=-1) - b * np.eye(d + 2, k=-2)
    R = np.zeros((d + 2, 2))
    R[0] = [a, b]
    R[1, 0] = b
    A = np.linalg.inv(D)
    return A @ R, s * s * A @ A.T


def bridge(params, left, right, d):
    # Conditional mean and covariance of the missing d positions (one covariance per coordinate).
    M, K = future(params, d)
    mu = M @ left
    W = K[:-2, -2:] @ np.linalg.inv(K[-2:, -2:])
    return mu[:-2] + W @ (right - mu[-2:]), K[:-2, :-2] - W @ K[-2:, :-2]


def draw_missing(params, left, right, d, rng, count):
    """Sample interior paths conditional on one pair of endpoint tracklets."""
    mean, K = bridge(params, left, right, d)
    return mean + np.linalg.cholesky(K) @ rng.standard_normal((count, d, 2))


def match(a, b):
    return linear_sum_assignment(cdist(a, b) ** 2)[1]


def block(obs, l, r):
    a = obs[l]
    b = obs[r]
    left = np.stack([a, obs[l - 1][match(a, obs[l - 1])]], 1)
    right = np.stack([b, obs[r + 1][match(b, obs[r + 1])]], 1)
    mid = []
    for t in range(l + 1, r):
        v = obs[t][np.isfinite(obs[t, :, 0])]
        mid.append(v if not mid else v[match(mid[-1], v)])
    return left, np.stack(mid, 1), right


def energy(params, left, mid, right):
    # Costs for all (incoming identity, intermediate tracklet or absent slot, outgoing detection).
    n, m, d = len(left), len(mid), mid.shape[1]
    M, K = future(params, d)
    mu = M @ left
    visible = np.concatenate(
        [
            np.broadcast_to(mid[:, None], (m, n, d, 2)),
            np.broadcast_to(right[None], (m, n, 2, 2)),
        ],
        2,
    )

    def cost(u, k):
        z = u.reshape(-1, len(k), 2)
        return (0.5 * (z * (np.linalg.inv(k) @ z)).sum((1, 2))).reshape(u.shape[:-2])

    E = np.empty((n, n, n))
    E[:, :m] = cost(visible[None] - mu[:, None, None], K)
    # Marginal likelihood p(right|left) integrates out the hidden path.
    # Normalizers cancel because each assignment uses the same number of slots.
    E[:, m:] = cost(right[None] - mu[:, None, -2:], K[-2:, -2:])[:, None]
    return E


def gibbs(E, seed, chains=8, burn=240, keep=128):
    # Randomly pair incoming tracks and draw both permutations jointly (four choices).
    rng = np.random.default_rng(seed)
    B, n, _ = E.shape[:3]
    assert n % 2 == 0
    j = rng.random((B, chains, n)).argsort(-1)
    k = rng.random((B, chains, n)).argsort(-1)
    batch = np.arange(B)[:, None, None]
    chain = np.arange(chains)[None, :, None]
    out = []
    for it in range(burn + keep):
        h = rng.random(j.shape).argsort(-1)
        a, b = h[..., ::2], h[..., 1::2]
        A = (batch, chain, a)
        D = (batch, chain, b)
        ja, jb, ka, kb = j[A], j[D], k[A], k[D]
        cost = np.stack(
            [
                E[batch, a, x, u] + E[batch, b, y, v]
                for x, y in [(ja, jb), (jb, ja)]
                for u, v in [(ka, kb), (kb, ka)]
            ],
            -1,
        )
        temperature = 1 + 9 * max(0, 1 - 2 * it / max(1, burn))
        pick = (rng.gumbel(size=cost.shape) - cost / temperature).argmax(-1)
        j[A], j[D] = np.where(pick >= 2, jb, ja), np.where(pick >= 2, ja, jb)
        k[A], k[D] = np.where(pick % 2, kb, ka), np.where(pick % 2, ka, kb)
        if it >= burn:
            out.append(k.copy())
    draws = np.stack(out, 2)
    # Return P(incoming identity | outgoing detection), separately by chain half.
    result = []
    for chunk in np.split(draws, 2, axis=1):
        ids = chunk + np.arange(B)[:, None, None, None] * n * n + np.arange(n) * n
        result.append(
            np.bincount(ids.ravel(), minlength=B * n * n)
            .reshape(B, n, n)
            .transpose(0, 2, 1)
            / (keep * chains / 2)
        )
    return np.stack(result)


def old(f, net, obs, seed):
    y = complete(obs)
    h = sample(
        (logits(net, y, True) / 0.65).expand(12, -1, -1, -1),
        np.random.default_rng(seed + 3700),
    ).numpy()
    return paths(correct(f, y, h, seed * 100 + 1000000, 24))


def empirical(x, n):
    return np.eye(n)[x].mean(0)


def evaluate(f, net, params, n, seeds):
    blocks = []
    movies = []
    for seed in seeds:
        y, ids = simulate(n, 128, seed)
        mask = hide(ids, seed + 10000)
        obs = np.where(mask[..., None], np.nan, y)
        arcs = []
        for l in np.where(np.diff(mask.any(1).astype(int)) == 1)[0]:
            r = l + 1
            while mask[r].any():
                r += 1
            arcs.append((int(l), int(r), len(blocks)))
            blocks.append(block(obs, l, r))
        movies.append((obs, ids, mask, arcs, old(f, net, obs, seed)))
    estimates = {}
    for tag, p in [("Walk", [1.0, 0.0, 0.16]), ("Bridge", params)]:
        E = np.stack([energy(p, *args) for args in blocks])
        estimates[tag] = np.concatenate(
            [gibbs(b, 78000 + 100 * n + i) for i, b in enumerate(np.array_split(E, 4))],
            1,
        )
    rows = []
    for seed, (obs, ids, mask, arcs, history) in zip(seeds, movies):
        total = {k: np.eye(n) for k in estimates}
        prev = 0
        for l, r, j in arcs:
            # Only the scoring code uses the hidden identity mask.
            reentry = np.flatnonzero(mask[r - 1, ids[r - 1].argsort()[ids[r]]])
            truth = ids[r, reentry]
            prior = ids[l].argsort()[truth]

            def score(local, global_p):
                return dict(
                    local=float(
                        ((local[reentry] - np.eye(n)[prior]) ** 2).sum(-1).mean()
                    ),
                    global_brier=float(
                        ((global_p[reentry] - np.eye(n)[truth]) ** 2).sum(-1).mean()
                    ),
                    accuracy=float(np.mean(local[reentry].argmax(1) == prior)),
                )

            at_r = history[:, r].argsort(1)
            at_l = np.take_along_axis(history[:, l], at_r, 1)
            row = dict(
                seed=seed,
                n=n,
                left=l,
                right=r,
                d=r - l - 1,
                indices=reentry.tolist(),
                correct=prior.tolist(),
                methods={"Previous": score(empirical(at_l, n), empirical(at_r, n))},
            )
            for tag, values in estimates.items():
                a, b = values[:, j]
                P = (a + b) / 2
                # Preserve uncertainty within each complete run using the old sampler.
                # Approximate composition across runs, not a global joint draw.
                link = np.take_along_axis(history[:, prev], history[:, l].argsort(1), 1)
                total[tag] = empirical(link, n) @ total[tag]
                total[tag] = P @ total[tag]
                row["methods"][tag] = score(P, total[tag])
                if tag == "Bridge":
                    row["split"] = float(0.5 * abs(a - b).sum(-1).mean())
                    row["posterior"] = P[reentry].round(5).tolist()
            rows.append(row)
            prev = r
    return rows


def run():
    torch.set_num_threads(1)
    net = model()
    net.load_state_dict(
        {
            k: torch.tensor(v)
            for k, v in json.loads((OUT / "crowd_transport.json").read_text())[
                "weights"
            ].items()
        }
    )
    net.eval()
    params = learn()
    out = dict(params=params.tolist(), previous=[], rows=[])
    with tempfile.TemporaryDirectory() as d:
        f = compile_sampler(d)
        for n in (8, 16):
            out["previous"].extend(
                evaluate(f, net, params, n, [57000 + 100 * n + i for i in range(5)])
            )
            rows = evaluate(f, net, params, n, [80000 + 100 * n + i for i in range(10)])
            print(n, params, np.mean([r["split"] for r in rows]), flush=True)
            for tag in rows[0]["methods"]:
                print(
                    tag,
                    np.mean([list(r["methods"][tag].values()) for r in rows], axis=0),
                    flush=True,
                )
            out["rows"].extend(rows)
    (OUT / "missing_bridge.json").write_text(json.dumps(out, allow_nan=False))
    plot(out)


def plot(out):
    fig, ax = plt.subplots(1, 3, figsize=(12, 4), layout="constrained")
    for j, (tag, color) in enumerate(
        zip(["Previous", "Walk", "Bridge"], ["#7d8da5", "#cc763a", "#007968"])
    ):
        for i, k in enumerate(["local", "accuracy", "global_brier"]):
            vals = [
                np.mean([r["methods"][tag][k] for r in out["rows"] if r["n"] == n])
                for n in (8, 16)
            ]
            ax[i].bar(
                np.arange(2) + 0.27 * (j - 1), vals, 0.255, color=color, label=tag
            )
    for a, title in zip(
        ax,
        ["Local Brier at return", "Local top-1 accuracy", "First-frame identity Brier"],
    ):
        a.set(
            xticks=range(2),
            xticklabels=["8", "16"],
            xlabel="Bubbles",
            title=title,
            ylim=(0, 1.05) if title != "Local Brier at return" else (0, 0.55),
        )
        a.spines[["top", "right"]].set_visible(False)
    fig.legend(
        *ax[0].get_legend_handles_labels(),
        loc="outside lower center",
        ncol=3,
        frameon=False
    )
    fig.savefig(OUT / "missing_bridge.png", dpi=165)


if __name__ == "__main__":
    run()
