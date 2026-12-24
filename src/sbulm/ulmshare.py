"""Cross-mouse interpolation of released tracks, not raw association labels."""

import io
import json
import lzma
from pathlib import Path
import sys
import urllib.request

import matplotlib.pyplot as plt
import numpy as np
from scipy.special import softmax
import torch
from torch import nn

REV = "81ba7484c309212c05a48dceff030a7d01d55056"
OUT = Path("results/ulmshare")
OBS = np.r_[0:4, 7:11]
GAP = np.arange(4, 7)
N = 2000


def load(folder, i):
    import ijson

    path = folder / f"mouse{i}.xz"
    if not path.exists():
        url = (
            f"https://media.githubusercontent.com/media/provostultrasoundlab/ulmshare/{REV}/"
            f"examples_ulm/mouse_{i}/acquisition_1/tracks.json.xz"
        )
        with urllib.request.urlopen(
            urllib.request.Request(url, headers={"Range": "bytes=0-2097151"}), timeout=90
        ) as f:
            data = f.read(2097152)
        if len(data) != 2097152:
            raise ValueError("Short download")
        path.write_bytes(data)
    # Only complete records from this prefix of the XZ stream are read.
    raw = lzma.LZMADecompressor().decompress(path.read_bytes(), max_length=48000000)
    meta = next(ijson.items(io.BytesIO(raw), "metadata"))
    assert meta["frame_rate_hz"] == 1000 and meta["units"] == dict(x="mm", z="mm", t="frame")
    rows, durations = [], []
    for t in ijson.items(io.BytesIO(raw), "all_tracks.item.tracks.item", use_float=True):
        p = np.array([[x[k] for k in ("x", "z", "t")] for x in t["p"][:11]], dtype=float)
        if len(p) == 11 and np.isfinite(p).all() and (np.diff(p[:, 2]) == 1).all():
            rows.append(p[:, :2] * 1000)
            times = [
                d["t"]
                for d in t["p"]
                if d["t"] is not None and d["x"] is not None and d["z"] is not None
            ]
            durations.append(max(times) - min(times))
        if len(rows) == N:
            return np.array(rows), np.array(durations)
    raise ValueError("Insufficient tracks")


def linear(x):
    return x[:, 3:4] + (x[:, 4:5] - x[:, 3:4]) * np.arange(1, 4)[None, :, None] / 4


def matern(x, length, nugget):
    # Ordinary kriging, unknown constant mean per coordinate.
    r = np.sqrt(3) * abs(np.subtract.outer(np.arange(11), np.arange(11))) / length
    cov = (1 + r) * np.exp(-r)
    k = cov[np.ix_(OBS, OBS)] + np.eye(8) * nugget
    w = np.linalg.solve(k, cov[np.ix_(OBS, GAP)]).T
    v = np.linalg.solve(k, np.ones(8))
    w += (1 - w.sum(1, keepdims=True)) * v / v.sum()
    return w @ x


def inputs(x):
    return torch.Tensor(np.diff(x, axis=1).reshape(len(x), 14) / 20)


def mixture(out):
    w = out[:, :2].log_softmax(1)
    mu = out[:, 2:14].reshape(-1, 2, 6)
    sd = 0.03 + nn.functional.softplus(out[:, 14:16])
    return w, mu, sd


def fit(x, y, density):
    torch.manual_seed(103)
    net = nn.Sequential(
        nn.Linear(14, 48), nn.SiLU(), nn.Linear(48, 48), nn.SiLU(), nn.Linear(48, 16 if density else 6)
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.003)
    a, b = inputs(x), torch.Tensor((y - linear(x)).reshape(-1, 6) / 10)
    for _ in range(18):
        for i in torch.randperm(len(a)).split(256):
            out = net(a[i])
            if density:
                w, mu, sd = mixture(out)
                ll = w - 6 * sd.log() - 0.5 * (mu - b[i, None]).square().sum(2) / sd.square()
                loss = -ll.logsumexp(1).mean()
            else:
                loss = (out - b[i]).square().mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    return net.eval()


@torch.no_grad()
def predict(net, x, density=False):
    out = net(inputs(x))
    if not density:
        return linear(x) + 10 * out.numpy().reshape(-1, 3, 2)
    w, mu, sd = [t.numpy() for t in mixture(out)]
    w = softmax(w, 1)
    mean = (w[:, :, None] * mu).sum(1)
    var = (w[:, :, None] * (sd[:, :, None] ** 2 + (mu - mean[:, None]) ** 2)).sum(1)
    return linear(x) + 10 * mean.reshape(-1, 3, 2), 10 * np.sqrt(var.reshape(-1, 3, 2).sum(2))


@torch.no_grad()
def sample(net, x, rng):
    w, mu, sd = [t.numpy() for t in mixture(net(inputs(x)))]
    i = (rng.random(len(x)) > np.exp(w[:, 0])).astype(int)
    key = np.arange(len(x)), i
    z = mu[key] + sd[key][:, None] * rng.normal(size=(len(x), 6))
    return linear(x) + 10 * z.reshape(-1, 3, 2)


def main(folder):
    torch.set_num_threads(1)
    folder.mkdir(exist_ok=True, parents=True)
    OUT.mkdir(exist_ok=True, parents=True)
    paths, durations = zip(*(load(folder, i) for i in range(1, 11)))
    tracks = np.stack(paths)
    train = tracks[:4].reshape(-1, 11, 2)
    x, y = train[:, OBS], train[:, GAP]
    _, length, nugget = min(
        (np.mean((matern(x, l, n) - y) ** 2), l, n)
        for l in [1, 3, 10, 30, 100]
        for n in [0, 0.0001, 0.001, 0.01, 0.1]
    )
    ann = fit(x, y, False)
    gen = fit(x, y, True)
    rng = np.random.default_rng(77)
    synthetic = np.arange(11)[None, :, None] * rng.normal(0, 12, (N, 1, 2)) + rng.normal(
        0, 5, (N, 11, 2)
    )
    pool = np.concatenate([*tracks[4:], synthetic])
    x, y = pool[:, OBS], pool[:, GAP]
    pred, scale = predict(gen, x, True)
    methods = {
        "Linear": linear(x),
        "Matern": matern(x, length, nugget),
        "MLP": predict(ann, x),
        "Mixture": pred,
    }
    results = {}
    for name, value in methods.items():
        e = np.linalg.norm(value - y, axis=2)
        s = scale if name == "Mixture" else np.ones_like(e)
        q = np.quantile((e / s)[: 2 * N], 0.9, method="higher")
        rows = {}
        for case, sl in [("test", slice(2 * N, 6 * N)), ("synthetic", slice(6 * N, None))] + [
            (str(i), slice((i - 5) * N, (i - 4) * N)) for i in range(7, 11)
        ]:
            rows[case] = dict(
                rmse_um=np.sqrt(np.mean(e[sl] ** 2)),
                median_um=np.median(e[sl]),
                coverage=np.mean(e[sl] <= q * s[sl]),
                radius_um=np.mean(q * s[sl]),
            )
        results[name] = rows
        print(name, rows["test"], rows["synthetic"])
    test = tracks[6:].reshape(-1, 11, 2)
    vel = np.diff(test, axis=1)
    # Three-frame secants. Reciprocal circumradius in inverse millimetres.
    u = test[:, 3:8] - test[:, :5]
    v = test[:, 6:11] - test[:, 3:8]
    den = np.prod([np.linalg.norm(w, axis=2) for w in (u, v, u + v)], axis=0)
    twice_area = abs(u[..., 0] * v[..., 1] - u[..., 1] * v[..., 0])
    curvature = 2000 * twice_area[den > 0] / den[den > 0]
    dynamics = dict(
        quantiles=[0.1, 0.5, 0.9],
        track_span_ms=np.quantile(durations[6:], [0.1, 0.5, 0.9]).tolist(),
        curvature_per_mm=np.quantile(curvature, [0.1, 0.5, 0.9]).tolist(),
        speed_mm_s=np.quantile(np.linalg.norm(vel, axis=2), [0.1, 0.5, 0.9]).tolist(),
        acceleration_m_s2=np.quantile(
            np.linalg.norm(np.diff(vel, axis=1), axis=2), [0.1, 0.5, 0.9]
        ).tolist(),
    )
    report = dict(
        source_commit=REV,
        mice_train=[1, 2, 3, 4],
        mice_cal=[5, 6],
        mice_test=[7, 8, 9, 10],
        windows_per_mouse=N,
        length=length,
        nugget=nugget,
        metrics=results,
        dynamics=dynamics,
    )
    (OUT / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6), layout="constrained")
    names = list(results)
    for ax, metric, title in zip(axes[:2], ["rmse_um", "coverage"], ["Gap RMSE (µm)", "Coverage (%)"]):
        for i, name in enumerate(names):
            vals = [
                results[name][str(j)][metric] * (100 if metric == "coverage" else 1)
                for j in range(7, 11)
            ]
            ax.scatter(np.arange(4) * 0.06 + i - 0.09, vals, c="#087672", s=20)
            ax.hlines(np.mean(vals), i - 0.3, i + 0.3, color="#b65421")
        ax.set_xticks(range(4), names, rotation=20)
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.2)
    axes[1].axhline(90, ls=":", c=".4")
    idx = np.argsort(np.linalg.norm(test[:, 7] - test[:, 3], axis=1))[len(test) // 2]
    a = test[idx] - test[idx, 3]
    draws = sample(gen, np.repeat(a[None, OBS], 60, axis=0), rng)
    axes[2].plot(
        np.arange(3, 8),
        np.column_stack([np.zeros(60), draws[:, :, 0], np.full(60, a[7, 0])]).T,
        color="#087672",
        alpha=0.10,
    )
    axes[2].plot(OBS, a[OBS, 0], "o", color="black", label="Visible")
    axes[2].plot(GAP, a[GAP, 0], "x", color="#b65421", label="Masked", ms=8, mew=2)
    axes[2].set(title="One gap, 60 draws", xlabel="Frame", ylabel="Lateral offset (µm)")
    axes[2].legend(fontsize=8)
    fig.savefig(OUT / "tracks.png", dpi=140)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
