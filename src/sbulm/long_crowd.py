"""Amortized eight-target bridge with missed detections and one-frame lookahead."""

from pathlib import Path
import json, sys
import torch
import numpy as np
import matplotlib.pyplot as plt
from .long_bridge import phases, OUT

N = 8


def simulate(seed, b, T, pool):
    g = np.random.default_rng(seed)
    t = np.arange(T)[None, :, None, None]
    x = g.uniform(0.5, 1.3, (b, 1, N, 2)) * np.sin(
        g.uniform(0.06, 0.18, (b, 1, N, 2)) * t + g.uniform(0, 6.28, (b, 1, N, 2))
    )
    x += g.normal(0, 0.065, x.shape)
    phase = []
    for _ in range(b * N):
        d = [g.uniform(-np.pi, np.pi)]
        while len(d) < T:
            d.extend(pool[g.integers(len(pool))])
        phase.append(np.cumsum(d[:T]))
    p = np.array(phase).reshape(b, N, T).transpose(0, 2, 1)
    visible = np.ones((b, T, N), bool)
    for i in range(1, T - 1):
        visible[:, i] = g.random((b, N)) < np.where(visible[:, i - 1], 0.92, 0.45)
    order = (g.random(visible.shape) + 2 * (~visible)).argsort(-1)
    order[:, 0] = np.arange(N)
    q = np.concatenate([x, p[..., None]], -1)
    obs = np.take_along_axis(q, order[..., None], 2)
    mask = np.take_along_axis(visible, order, 2)
    obs[~mask] = 0
    return tuple(map(torch.as_tensor, (obs.astype("f"), mask, order)))


def pair_features(last, velocity, age, y, future, valid):
    # Rows are detections. Columns are persistent slots. Missing rows carry no position.
    dt = age[:, None, :]
    delta = y[:, :, None, :2] - last[:, None, :, :2]
    pred = delta - dt[..., None] * velocity[:, None]
    d = lambda z: z.square().sum(-1)
    scale = 0.012 + 0.005 * dt**2
    phase = (1 - (y[:, :, None, 2] - last[:, None, :, 2]).cos()) / dt
    extrap = y[:, :, None, :2] + delta / dt[..., None]
    future_cost = d(extrap[:, :, :, None] - future[:, None, None, :, :2])
    best = future_cost.masked_fill(~valid[:, None, None, :], 100).amin(-1)
    return torch.stack(
        [
            torch.log1p(d(pred) / scale),
            torch.log1p(d(delta) / scale),
            phase,
            (dt.log()).expand_as(phase),
            torch.log1p(best / 0.03).clamp(max=4),
        ],
        -1,
    )


def update(last, v, age, y, mask, assignment):
    i = assignment.argsort(1)
    z = y.gather(1, i[:, :, None].expand(-1, -1, 3))
    ok = mask.gather(1, i)
    slope = (z[:, :, :2] - last[:, :, :2]) / age[:, :, None]
    return (
        torch.where(ok[:, :, None], z, last),
        torch.where(ok[:, :, None], 0.65 * slope + 0.35 * v, v),
        torch.where(ok, 1.0, age + 1),
    )


def balance(score, mask):
    # Exchangeable dummy rows absorb the mass of unobserved tracks.
    z = torch.where(mask[:, :, None], score, 0.0)
    for _ in range(4):
        z = z.log_softmax(2).log_softmax(1)
    return z.log_softmax(2)


def initial(y):
    return y, torch.zeros_like(y[:, :, :2]), torch.ones_like(y[:, :, 0])


def train(data, iq=True, look=True):
    obs, vis, ids = data
    st = initial(obs[:, 0])
    blocks = []
    for t in range(1, obs.shape[1] - 1):
        f = pair_features(*st, obs[:, t], obs[:, t + 1], vis[:, t + 1])
        blocks.append((f, vis[:, t], ids[:, t]))
        st = update(*st, obs[:, t], vis[:, t], ids[:, t])
    x, m, y = map(torch.cat, zip(*blocks))
    coeff = torch.tensor([-1.0, -0.3, -3.0, 0.0, -0.25], requires_grad=True)
    enabled = torch.tensor([1.0, 1.0, float(iq), 1.0, float(look)])
    opt = torch.optim.Adam([coeff], lr=0.055)
    rng = torch.Generator().manual_seed(920)
    for _ in range(12):
        for j in torch.randperm(len(x), generator=rng).split(256):
            q = balance(x[j] @ (coeff * enabled), m[j])
            loss = -q.gather(2, y[j, :, None]).squeeze(2)[m[j]].mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    return coeff.detach() * enabled


def match(z, g):
    # Randomized order in the observations. Sample each real detection without replacement.
    used = torch.zeros_like(z[:, 0], dtype=torch.bool)
    noise = -torch.empty(z.shape).exponential_(generator=g).log()
    path = []
    for j in range(N):
        a = (z[:, j] + noise[:, j]).masked_fill(used, -torch.inf).argmax(1)
        used.scatter_(1, a[:, None], True)
        path.append(a)
    return torch.stack(path, 1)


def paths(obs, vis, theta, count=48, seed=95):
    b, T = vis.shape[:2]
    rng = torch.Generator().manual_seed(seed)
    repeat = lambda x: x.repeat_interleave(count, 0)
    st = initial(repeat(obs[:, 0]))
    hist = [torch.arange(N).expand(b, count, N)]
    for t in range(1, T):
        y, m = repeat(obs[:, t]), repeat(vis[:, t])
        f = pair_features(
            *st,
            y,
            repeat(obs[:, min(t + 1, T - 1)]),
            repeat(vis[:, t + 1]) if t + 1 < T else torch.zeros_like(m),
        )
        assignment = match(balance(f @ theta, m), rng)
        st = update(*st, y, m, assignment)
        hist.append(assignment.reshape(b, count, N))
    return torch.stack(hist, 1)


def score(hist, vis, ids):
    # Truth is used only here. Compare identities with their initial labels.
    b, T, c, n = hist.shape
    inv = ids.argsort(-1)
    visible = vis.gather(2, inv)
    a = hist.gather(3, inv[:, :, None, :].expand(-1, -1, c, -1))
    p = torch.nn.functional.one_hot(a, n).float().mean(2)
    ok = p.argmax(-1) == torch.arange(n)
    brier = (p - torch.eye(n)).square().sum(-1)
    ret = visible[:, 1:] & ~visible[:, :-1]
    # Local bridge: fraction of paths linking each return to its last true detection.
    last = a[:, 0]
    linked = []
    for t in range(1, T):
        linked.append((last == a[:, t]).float().mean(1))
        last = torch.where(visible[:, t, None], a[:, t], last)
    local = torch.stack(linked, 1)
    return dict(
        missing=float((~visible).float().mean()),
        returns=int(ret.sum()),
        link_mass=float(local[ret].mean()),
        return_accuracy=float(ok[:, 1:][ret].float().mean()),
        final_accuracy=float(ok[:, -1].float().mean()),
        final_brier=float(brier[:, -1].mean()),
        scene_accuracy=ok[:, -1].float().mean(-1).numpy(),
    )


def main(folder):
    pools = {i: phases(np.load(folder / f"iq{i}.npy"), 3)[0] for i in (10, 11, 12)}
    trainset = simulate(35, 128, 40, pools[10])
    methods = {
        "Position": train(trainset, False),
        "Causal IQ": train(trainset, True, False),
        "Bridge IQ": train(trainset),
    }
    print(methods, flush=True)
    rows = {}
    intervals = {}
    for m in [11, 12]:
        for T in (64, 128):
            obs, vis, ids = simulate(12000 + m * 200 + T, 32, T, pools[m])
            cell = {}
            end = {}
            for name, theta in methods.items():
                h = paths(obs, vis, theta)
                cell[name] = score(h, vis, ids)
                end[name] = cell[name].pop("scene_accuracy")
                print(m, T, name, cell[name], flush=True)
            j = np.random.default_rng(42).integers(32, size=(4000, 32))
            intervals[f"{m}_{T}"] = {
                name: np.quantile(
                    (end["Bridge IQ"] - end[name])[j].mean(1), [0.025, 0.975]
                ).tolist()
                for name in ("Position", "Causal IQ")
            }
            rows[f"{m}_{T}"] = cell
    OUT.mkdir(exist_ok=True, parents=True)
    (OUT / "returns.json").write_text(
        json.dumps(
            dict(
                scenes=32,
                paths=48,
                coefficients={k: v.tolist() for k, v in methods.items()},
                scores=rows,
                bridge_minus_control_final_accuracy_95=intervals,
            ),
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )
    fig, ax = plt.subplots(1, 3, figsize=(10.5, 3.7), layout="constrained")
    for axis, key, title in zip(
        ax,
        ["link_mass", "return_accuracy", "final_accuracy"],
        ["A   Last detection linked", "B   Identity at return", "C   Final identity"],
    ):
        for i, (name, col) in enumerate(
            zip(methods, ["#8595ac", "#c16338", "#087971"])
        ):
            axis.bar(
                np.arange(4) + (i - 1) * 0.25,
                [row[name][key] for row in rows.values()],
                0.24,
                label=name,
                color=col,
            )
        axis.set(
            title=title,
            ylim=(0, 1),
            ylabel="Mean probability" if key == "link_mass" else "Accuracy",
        )
        axis.set_xticks(np.arange(4), ["64", "128", "64", "128"])
        axis.set_xlabel("Mouse 11            Mouse 12\nFrames")
        axis.spines[["top", "right"]].set_visible(False)
        if key != "link_mass":
            axis.axhline(0.125, ls=":", color=".25")
    fig.legend(
        *ax[0].get_legend_handles_labels(),
        loc="outside lower center",
        ncols=3,
        frameon=False,
    )
    fig.savefig(OUT / "returns.png", dpi=150)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
