"""Unbalanced fragment counts via a KL bridge with explicit birth and end edges."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from scipy.optimize import linear_sum_assignment


def batch(samples):
    graphs = [a[0] for a in samples]
    counts = [len(g["start"]) for g in graphs]
    off = np.r_[0, np.cumsum(counts)]
    i, j = [
        np.concatenate([o + g[key] for o, g in zip(off, graphs)]) for key in ("i", "j")
    ]
    y = np.concatenate(
        [
            np.where(z["next"] < 0, -1, o + z["next"])
            for o, (_, z, _) in zip(off, samples)
        ]
    )
    hit = y[i] == j
    start = np.ones(len(y), bool)
    start[j[hit]] = False
    if hit.sum() != (y >= 0).sum():
        raise ValueError("Training target outside graph")
    inputs = {
        key: torch.as_tensor(np.vstack([g[key] for g in graphs]), dtype=torch.float64)
        for key in ("motion", "amplitude", "hold", "drift", "full")
    }
    labels = tuple(torch.as_tensor(a, dtype=torch.float64) for a in [hit, y < 0, start])
    return inputs, (torch.from_numpy(i), torch.from_numpy(j), int(off[-1])), labels, off


def project(logits, graph, steps=32, check=False):
    """Minimize KL to (exp(s),1,1) with unit tail and head marginals.

    P_ij = a_i exp(s_ij) b_j. End and birth masses are a_i and b_j.
    """
    if steps < 1 or (check and steps < 8):
        raise ValueError("Too few scaling steps")
    i, j, n = graph
    w = logits.clamp(-35, 12).exp()
    zero = w.new_zeros(n)
    b = zero + 1
    for step in range(steps):
        a = 1 / (1 + zero.index_add(0, i, w * b[j]))
        b = 1 / (1 + zero.index_add(0, j, w * a[i]))
        if check and step % 8 == 7:
            err = (a * (1 + zero.index_add(0, i, w * b[j])) - 1).abs().max()
            if err < 1e-9:
                break
    if check and err >= 1e-9:
        raise RuntimeError(f"Incorrect transport marginals: {err}")
    return w * a[i] * b[j], a, b


class Potential(nn.Module):
    def __init__(self, kind):
        super().__init__()
        self.kind = kind
        self.motion = nn.Parameter(
            torch.tensor([4.0, 0.55, 0.6, -1.0, 0.0, 0.0], dtype=torch.float64)
        )
        self.signal = nn.Parameter(
            torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0], dtype=torch.float64)
        )
        self.precision = nn.Parameter(torch.zeros((2, 5), dtype=torch.float64))

    def forward(self, x, geometry=False):
        z = x["motion"]
        w = self.motion
        # Positive loss scales for displacement, change of velocity and speed.
        s = w[0] - torch.log1p(z[:, :3]) @ F.softplus(w[1:4]) + z[:, 3:] @ w[4:]
        if geometry or self.kind == "motion":
            return s
        mag = x["amplitude"]
        s = s + torch.cat([mag, mag[:, 0:1].square()], 1) @ self.signal
        if self.kind == "amplitude":
            return s
        key = "full" if self.kind == "ends" else self.kind
        phase = x[key]
        for m in range(1 if self.kind == "ends" else 2):
            # Von Mises log likelihood ratio to the circular uniform law.
            # Condition concentration on phase confidence and measured SNR.
            h = torch.stack(
                [
                    torch.ones_like(s),
                    phase[:, m + 2],
                    mag[:, 1],
                    mag[:, 2],
                    mag[:, 3] if m else mag[:, 0],
                ],
                dim=1,
            )
            k = F.softplus(h @ self.precision[m])
            s = s + k * (phase[:, m] - 1) - torch.log(torch.special.i0e(k))
        return s


def objective(prob, labels, loss):
    p, a, b = prob
    y, r, t = labels
    if loss == "brier":
        return (
            (p - y).square().sum() + 0.5 * ((a - r).square() + (b - t).square()).sum()
        ) / len(a)
    if loss != "nll":
        raise ValueError(loss)
    return -(y @ p.log() + 0.5 * (r @ a.log() + t @ b.log())) / len(a)


def train(samples, dev, kind, loss="brier", epochs=36):
    model = Potential(kind)
    opt = torch.optim.AdamW(model.parameters(), lr=0.045, weight_decay=0.006)
    rng = np.random.default_rng(102)
    test, graph, target, _ = batch(dev)
    best = float("inf")
    for epoch in range(epochs):
        for idx in np.array_split(rng.permutation(len(samples)), 8):
            x, edges, y, _ = batch([samples[j] for j in idx])
            opt.zero_grad()
            val = objective(project(model(x), edges), y, loss)
            val.backward()
            opt.step()
        with torch.no_grad():
            metrics = objective(
                project(model(test), graph, steps=100), target, loss
            ).item()
            if metrics < best:
                best = metrics
                state = {key: v.clone() for key, v in model.state_dict().items()}
                selected = epoch + 1
    model.load_state_dict(state)
    return model.eval(), dict(
        epoch=selected,
        loss=loss,
        validation=best,
        weights={k: v.tolist() for k, v in state.items()},
    )


def decode(P, stop):
    # Minimum expected outgoing classification loss, enforcing exclusivity.
    n = len(P)
    _, col = linear_sum_assignment(-np.column_stack([P, np.diag(stop)]))
    return np.where(col < n, col, -1)


def draw_cover(P, rng):
    """Randomized Birkhoff decomposition of a partial matching, one draw.

    Each entry has marginal P_ij. This lift specifies one possible dependence
    between edge decisions, with no claim of sampling a Gibbs law on covers.
    """
    n = len(P)
    M = np.block([[P, np.diag(1 - P.sum(1))], [np.diag(1 - P.sum(0)), P.T]])
    if M.min() < -1e-8:
        raise ValueError("Not a partial matching")
    u = rng.random()
    for _ in range(M.size):
        i, j = linear_sum_assignment(-np.log(M.clip(min=1e-300)))
        mass = M[i, j].min()
        if mass <= 0:
            raise ValueError("Numerically singular matching support")
        if u < mass:
            return np.where(j[:n] < n, j[:n], -1)
        u -= mass
        M[i, j] -= mass
    raise RuntimeError("Decomposition incomplete")


def polish(p, a, b):
    """Finish the log-dual solve with damped Newton steps (batched, padded)."""
    m = p.shape[1]
    for _ in range(40):
        row = p.sum(2) + a
        col = p.sum(1) + b
        if max(abs(row - 1).max(), abs(col - 1).max()) < 1.0e-10:
            return p, a, b
        pt = p.transpose(0, 2, 1)
        ratio = pt / row[:, None, :]
        H = col[:, :, None] * np.eye(m) - ratio @ p
        rhs = 1 - col - (ratio @ (1 - row)[..., None])[..., 0]
        db = np.linalg.solve(H, rhs[..., None])[..., 0]
        da = (1 - row - (p @ db[..., None])[..., 0]) / row
        r = np.maximum(1, np.maximum(abs(da).max(1), abs(db).max(1)))[:, None]
        left = np.exp(da / r)
        right = np.exp(db / r)
        a, b, p = a * left, b * right, p * left[:, :, None] * right[:, None, :]
    raise RuntimeError("Transport did not converge")


@torch.no_grad()
def infer(model, x, edges, off):
    p, a, b = [v.numpy() for v in project(model(x), edges)]
    i, j, n = edges
    sizes = np.diff(off)
    g = np.repeat(np.arange(len(sizes)), sizes)
    ix = np.arange(n) - off[g]
    P = np.zeros((len(sizes), sizes.max(), sizes.max()))
    P[g[i], ix[i], ix[j]] = p
    A, B = np.ones(P.shape[:2]), np.ones(P.shape[:2])
    A[g, ix] = a
    B[g, ix] = b
    P, A, B = polish(P, A, B)
    return [
        (mat[:m, :m], stop[:m], birth[:m])
        for mat, stop, birth, m in zip(P, A, B, sizes)
    ]


def trajectory_draw(movie, P, rng):
    """Sample exclusive paths and interpolate each unobserved interval."""
    q = draw_cover(P, rng)
    start = movie.start
    root = np.flatnonzero(~np.isin(np.arange(len(q)), q[q >= 0]))
    result = []
    for i in root:
        t = int(start[i])
        pieces = [movie.pos[i]]
        while q[i] >= 0:
            j = q[i]
            d = int(start[j] - start[i] - 2)
            u = np.arange(1, d)[:, None]
            step = rng.normal(0, 0.21, (d, 2)).cumsum(0)
            a, b = movie.pos[i, -1], movie.pos[j, 0]
            pieces.extend(
                [a + (b - a) * u / d + step[:-1] - step[-1] * u / d, movie.pos[j]]
            )
            i = j
        result.append((t, np.vstack(pieces)))
    return result


def evaluate(samples, models):
    inputs, edges, _, off = batch(samples)
    output = {}
    for key, model in models.items():
        post = infer(model, inputs, edges, off)
        output[key] = {}
        for k in (4, 8):
            totals = np.zeros(15)
            bins = np.zeros((10, 3))
            for (g, target, size), (P, end, birth) in zip(samples, post):
                if size != k:
                    continue
                y = target["next"]
                n = len(y)
                prob = np.column_stack([P, end])
                ix = np.arange(n)
                true = prob[ix, y]
                brier = (1 + np.square(prob).sum(1) - 2 * true).sum()
                conf = prob.max(1)
                ok = prob.argmax(1) == np.where(y < 0, n, y)
                np.add.at(
                    bins,
                    np.minimum(9, (10 * conf).astype(int)),
                    np.column_stack([np.ones(n), conf, ok]),
                )
                q = decode(P, end)
                assert len(np.unique(q[q >= 0])) == (q >= 0).sum()
                # Visible detections plus connection mass over missing frames.
                t = np.arange(48)
                start = g["start"]
                count = (
                    ((start[:, None] <= t) & (t <= start[:, None] + 2))
                    .sum(0)
                    .astype(float)
                )
                i, j = g["i"], g["j"]
                count += P[i, j] @ ((t > start[i, None] + 2) & (t < start[j, None]))
                metrics = [
                    n,
                    brier,
                    -np.log(true.clip(1.0e-30)).sum(),
                    abs(count - target["count"]).mean(),
                    abs(birth.sum() - k),
                    1,
                ]
                a = b = ix
                for _ in range(3):
                    a = np.where(a >= 0, q[a], -1)
                    b = np.where(b >= 0, y[b], -1)
                    metrics.extend(
                        [((a >= 0) & (a == b)).sum(), (a >= 0).sum(), (b >= 0).sum()]
                    )
                totals += metrics
            n, bs, ll, mae, bias, num = totals[:6]
            scores = dict(
                n=int(n),
                brier=bs / n,
                nll=ll / n,
                count_mae=mae / num,
                paths_mae=bias / num,
                ece=abs(bins[:, 1] - bins[:, 2]).sum() / n,
                bins=bins.tolist(),
            )
            for h, (hit, pred, truth) in enumerate(totals[6:].reshape(3, 3), 1):
                scores[f"f1_{h}"] = 2 * hit / (pred + truth)
                scores[f"pairs_{h}"] = int(truth)
            output[key][str(k)] = scores
    return output


def proxy(samples, models):
    x, edges, _, off = batch(samples)
    stats = {}
    for name, model in models.items():
        records = []
        for (_, target, _), (P, end, _) in zip(samples, infer(model, x, edges, off)):
            q = decode(P, end)
            y = target["next"]
            prob = np.column_stack([P, end])
            error = 1 + (prob**2).sum(1) - 2 * prob[np.arange(len(y)), y]
            records.append(
                [
                    len(y),
                    error.sum(),
                    ((q >= 0) & (q == y)).sum(),
                    (q >= 0).sum(),
                    (y >= 0).sum(),
                ]
            )
        n, brier, hit, pred, true = np.sum(records, axis=0)
        stats[name] = dict(
            n=int(n), brier=brier / n, pairs=int(true), f1=2 * hit / (pred + true)
        )
    return stats


class Transfer(nn.Module):
    def __init__(self, base, weights):
        super().__init__()
        self.base = base
        self.register_buffer("weights", weights)

    def forward(self, x):
        geom = self.base(x, geometry=True)
        signal = self.base(x) - geom
        a, b, c = self.weights
        return a * geom + b * signal + c


def transfer(samples, base):
    # No injection truth. The fitted objective measures agreement with visible
    # magnitude chains that were fragmented after tracking on the dev mouse.
    x, edges, y, _ = batch(samples)
    geom = base(x, geometry=True).detach()
    extra = base(x).detach() - geom
    init = torch.tensor([1.0, 1.0, 0.0], dtype=torch.float64)
    w = nn.Parameter(init.clone())
    opt = torch.optim.Adam([w], lr=0.055)
    for _ in range(100):
        opt.zero_grad()
        score = w[0] * geom + w[1] * extra + w[2]
        loss = (
            objective(project(score, edges, steps=48), y, "brier")
            + 0.0005 * (w - init).square().sum()
        )
        loss.backward()
        opt.step()
        with torch.no_grad():
            w[:2].clamp_(0, 3)
    return Transfer(base, w.detach())
