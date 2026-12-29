"""Variable-cardinality permutation flow with a paired-path MCMC teacher."""

import ctypes as ct
import tempfile, subprocess, time, json
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment
import torch
from torch import nn
import matplotlib.pyplot as plt

OUT = Path("results/long_bridge")


def compile_sampler(d):
    lib = Path(d) / "pair.so"
    subprocess.run(
        [
            "g++",
            "-std=c++17",
            "-O3",
            "-fPIC",
            "-shared",
            str(Path(__file__).with_name("pair_teacher.cpp")),
            "-o",
            str(lib),
        ],
        check=True,
    )
    f = ct.CDLL(str(lib)).draw
    arr = lambda typ: np.ctypeslib.ndpointer(dtype=typ, flags="C_CONTIGUOUS")
    f.argtypes = [
        arr("float64"),
        ct.c_int,
        ct.c_int,
        arr("int32"),
        ct.c_int,
        ct.c_int,
        ct.c_int,
        ct.c_uint,
        arr("int32"),
    ]
    f.restype = None
    return f


def movie(n, seed, T=24):
    r = np.random.default_rng(seed)
    x = r.normal(size=(n, 2)) * 0.42
    v = r.normal(size=x.shape) * 0.105
    y = []
    for _ in range(T):
        v = 0.9 * v - 0.019 * x + 0.045 * r.normal(size=x.shape)
        x += v
        y.append(r.permutation(x + 0.022 * r.normal(size=x.shape)))
    return np.stack(y)


def assignment(z):
    n = z.shape[-1]
    return np.stack(
        [linear_sum_assignment(a, maximize=True)[1] for a in z.reshape(-1, n, n)]
    ).reshape(z.shape[:-1])


def paths(h):
    x = np.broadcast_to(np.arange(h.shape[-1]), h.shape[:-2] + (h.shape[-1],))
    a = [x]
    for b in np.moveaxis(h, -2, 0):
        x = np.take_along_axis(b, x, -1)
        a.append(x)
    return np.stack(a, -2)


def links(x):
    return np.take_along_axis(x[..., 1:, :], x[..., :-1, :].argsort(-1), -1)


def teacher(f, y, seed, chains=4, burn=300, count=128, thin=5):
    T, n, _ = y.shape
    if n < 2 or T < 2 or y.shape[-1] != 2 or burn < 0 or min(count, thin, chains) < 1:
        raise ValueError("invalid sampler inputs")
    d = y[1:, None] - y[:-1, :, None]
    u = -0.5 * np.sum((d / 0.16) ** 2, -1)
    r = np.random.default_rng(seed)
    out = np.empty((chains, count, T, n), np.int32)
    for k in range(chains):
        h = paths(assignment(u + (0 if k == 0 else r.gumbel(size=u.shape) * 2))).astype(
            np.int32
        )
        f(
            np.ascontiguousarray(y, dtype=float),
            T,
            n,
            h,
            burn,
            thin,
            count,
            seed + k,
            out[k],
        )
    return links(out)


def marginal(a):
    return np.eye(a.shape[-1], dtype=np.float32)[a].mean(0)


def tv(a, b):
    return float(0.5 * np.abs(marginal(a) - marginal(b)).sum(-1).mean())


def score(a, b):
    p, q = paths(a)[:, 1:], paths(b)[:, 1:]
    return dict(identity=tv(p, q), end=tv(p[:, -1], q[:, -1]), link=tv(a, b))


def reference(f):
    train, test = [], []
    for n in (8, 16, 12):
        start = time.process_time()
        for j in range(32 if n != 12 else 10):
            y = movie(n, 55000 + n * 100 + j)
            held = j < 10
            kw = dict(chains=8, burn=3000, count=384, thin=20) if held else {}
            t = time.process_time()
            a = teacher(f, y, seed=550000 + 1000 * n + 10 * j, **kw)
            (test if held else train).append((y, a, time.process_time() - t))
        print(n, "teacher", time.process_time() - start, flush=True)
    return train, test


def geometry(y):
    d = y[:, 1:, None] - y[:, :-1, :, None]
    u = -0.5 * (d / 0.16).square().sum(-1)
    # Symmetric row and column scaling, equivariant to independent reorderings.
    a = u
    for _ in range(6):
        a = 0.5 * (a.log_softmax(-1) + a.log_softmax(-2))
    return d, u, a


def edges(g, h, t):
    d, u, a = g

    def changes(m):
        v = m[..., None] * d
        prev = v.sum(-3)
        nxt = v.sum(-2)
        prev = torch.cat([torch.zeros_like(prev[:, :1]), prev[:, :-1]], 1)
        nxt = torch.cat([nxt[:, 1:], torch.zeros_like(nxt[:, :1])], 1)
        return [
            (d - b).square().sum(-1) / 0.02
            for b in (prev[:, :, :, None], nxt[:, :, None])
        ]

    state = nn.functional.one_hot(h, d.size(-2)).float()
    z = [-u, -a, *changes(a.exp()), *changes(state), state, t.expand_as(state)]
    return torch.stack(z, -1).clamp_max(12.0)


def model():
    return nn.Sequential(nn.Linear(8, 16), nn.SiLU(), nn.Linear(16, 1))


def sample(z, r):
    return torch.from_numpy(assignment(z.detach().numpy() + r.gumbel(size=z.shape)))


def fit(data):
    torch.manual_seed(55)
    net = model()
    opt = torch.optim.AdamW(net.parameters(), lr=0.009)
    rng = np.random.default_rng(550)
    losses = []
    for epoch in range(36):
        batch = []
        for n in [8, 16]:
            group = [
                (y, a.reshape(-1, len(y) - 1, n)) for y, a, _ in data if y.shape[1] == n
            ]
            for ids in np.array_split(rng.permutation(len(group)), 4):
                y = torch.Tensor(np.stack([group[i][0] for i in ids]))
                g = geometry(y)
                goal = torch.tensor(
                    np.stack(
                        [group[i][1][rng.integers(len(group[i][1]))] for i in ids]
                    ),
                    dtype=torch.long,
                )
                t = torch.randint(4, (len(ids), 1, 1, 1)) / 4
                h = torch.where(
                    torch.rand(*goal.shape[:2], 1) < t[..., 0], goal, sample(g[1], rng)
                )
                z = net(edges(g, h, t)).squeeze(-1)
                loss = (
                    -(z.log_softmax(-1) + z.log_softmax(-2))
                    .gather(-1, goal[..., None])
                    .mean()
                    / 2
                )
                opt.zero_grad()
                loss.backward()
                opt.step()
                batch.append(loss.item())
        losses.append(float(np.mean(batch)))
    return net.eval(), losses


def correct(f, y, h, seed, sweeps):
    if (
        y.ndim != 3
        or y.shape[2] != 2
        or len(y) < 2
        or h.ndim != 3
        or h.shape[1:] != (len(y) - 1, y.shape[1])
        or sweeps < 1
        or not np.all(np.sort(h, -1) == np.arange(y.shape[1]))
    ):
        raise ValueError("invalid paths")
    y = np.ascontiguousarray(y, dtype=float)
    x = paths(h).astype(np.int32)
    a = np.empty_like(x)
    for k, b in enumerate(x):
        f(y, len(y), y.shape[1], b, 0, sweeps, 1, seed + k, a[k])
    return links(a)


@torch.no_grad()
def flow(net, y, seed, count=32, steps=4):
    r = np.random.default_rng(seed)
    g = tuple(a.expand(count, *a.shape[1:]) for a in geometry(torch.Tensor(y[None])))
    h = sample(g[1], r)
    for j in range(steps):
        z = net(edges(g, h, torch.tensor(j / steps))).squeeze(-1)
        h = torch.where(
            torch.tensor(r.random((*h.shape[:2], 1)) < 1 / (steps - j)), sample(z, r), h
        )
    return h.numpy()


@torch.no_grad()
def shared(net, y, seed, count=32):
    # Evaluate a single deterministic trunk, branch into random paths only at the end.
    g = geometry(torch.Tensor(y[None]))
    h = torch.from_numpy(assignment(g[1].numpy()))
    for j in range(4):
        z = net(edges(g, h, torch.tensor(j / 4))).squeeze(-1)
        if j < 3:
            h = torch.from_numpy(assignment(z.numpy()))
    return sample(z.expand(count, -1, -1, -1), np.random.default_rng(seed)).numpy()


def audit(data, f):
    train, test = data
    t = time.process_time()
    net, loss = fit(train)
    out = dict(
        loss=loss,
        fit_s=time.process_time() - t,
        teacher_train_s=sum(t for y, a, t in train),
        weights={k: v.tolist() for k, v in net.state_dict().items()},
        rows=[],
    )
    for j, (y, a, cpu) in enumerate(test):
        n = y.shape[1]
        q = a.reshape(-1, len(y) - 1, n)
        row = dict(n=n, teacher_ms=cpu * 1000, split=score(*np.split(q, 2)), methods={})
        for name, steps, corr in [
            ("Initial", 0, 0),
            ("Gibbs 8", 0, 8),
            ("Gibbs 16", 0, 16),
            ("Flow", 4, 0),
            ("Flow + 8", 4, 8),
            ("Shared + 8", -1, 8),
            ("Gibbs 64", 0, 64),
        ]:
            start = time.process_time()
            h = (
                shared(net, y, 900 + j)
                if steps == -1
                else flow(net, y, 900 + j, steps=steps)
            )
            if corr:
                h = correct(f, y, h, 200000 + j * 100, corr)
            ms = (time.process_time() - start) * 1000
            row["methods"][name] = dict(ms=ms, **score(h, q))
        out["rows"].append(row)
    (OUT / "crowd_transport.json").write_text(json.dumps(out, allow_nan=False))
    plot(out)


def plot(out):
    fig, ax = plt.subplots(1, 3, figsize=(12, 4), layout="constrained")
    for i, (k, title) in enumerate(
        zip(["identity", "link", "ms"], ["Identity TV", "Link TV", "CPU ms per movie"])
    ):
        for j, (name, color) in enumerate(
            zip(
                out["rows"][0]["methods"],
                [
                    "#8a99aa",
                    "#cc7c39",
                    "#bf5143",
                    "#466da6",
                    "#008578",
                    "#daa847",
                    "#643e72",
                ],
            )
        ):
            a = [
                [r["methods"][name][k] for r in out["rows"] if r["n"] == n]
                for n in (8, 12, 16)
            ]
            ax[i].bar(
                np.arange(3) + 0.13 * (j - 3),
                np.mean(a, 1),
                0.13,
                color=color,
                label=name,
            )
        if i < 2:
            ax[i].scatter(
                range(3),
                [
                    np.mean([r["split"][k] for r in out["rows"] if r["n"] == n])
                    for n in (8, 12, 16)
                ],
                color="black",
                marker="x",
                label="Split chains",
                zorder=4,
            )
        ax[i].set(
            xticks=range(3),
            xticklabels=["8", "12 (unseen)", "16"],
            xlabel="Bubbles",
            title=title,
        )
        ax[i].spines[["top", "right"]].set_visible(False)
    fig.legend(
        *ax[0].get_legend_handles_labels(),
        loc="outside lower center",
        ncol=8,
        frameon=False
    )
    fig.savefig(OUT / "crowd_transport.png", dpi=165)


if __name__ == "__main__":
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory() as d:
        f = compile_sampler(d)
        audit(reference(f), f)
