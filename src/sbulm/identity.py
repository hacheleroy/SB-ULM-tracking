"""Soft permutation histories on synthetic crossings and blinded ULMShare relinking."""

from pathlib import Path
import sys, json, io, lzma
import numpy as np
from scipy.special import softmax, expit
from scipy.spatial import cKDTree
from scipy.optimize import minimize_scalar
import matplotlib.pyplot as plt
from .three_bubbles import run, scenes, F, Q, PERMS

OUT = Path("results/identity")


def sample(a, sigma, temp, seed, draws=1024):
    # Same Gumbel variables and hard readout across temperatures.
    rng = np.random.default_rng(seed)
    state = np.stack([a[0], a[0] * 0])
    state = np.broadcast_to(state, (draws, 2, 3, 2)).copy()
    cov = np.diag([sigma**2, 0.6**2])
    index = np.zeros(draws, int)
    for frame in a[1:]:
        pred = np.einsum("ij,njkl->nikl", F, state)
        cov = F @ cov @ F.T + Q
        var = cov[0, 0] + sigma**2
        gain = cov[:, 0] / var
        cov = cov - np.outer(gain, cov[0])
        obs = frame[PERMS]
        logits = -0.5 * np.square(obs[None] - pred[:, None, 0]).sum((2, 3)) / var
        z = logits + rng.gumbel(size=logits.shape)
        hard = z.argmax(1)
        index = 6 * index + hard
        if temp == 0:
            measurement = obs[hard]
        else:
            measurement = (softmax(z / temp, axis=1) @ obs.reshape(6, 6)).reshape(
                -1, 3, 2
            )
        state = pred + gain[None, :, None, None] * (measurement - pred[:, 0])[:, None]
    return index


def compare(p, draws):
    q = np.bincount(draws, minlength=len(p)) / len(draws)
    return [0.5 * abs(q - p).sum(), p[q == 0].sum(), abs(q[p.argmax()] - p.max())]


def simulate():
    report = {}
    for sigma in [0.12, 0.24]:
        a = scenes(472100, 128, sigma)
        post = np.exp(run(a, sigma)[0])
        rows = {name: [] for name in ["iid", "hard", "soft_0.3", "soft_1"]}
        for i, (obs, p) in enumerate(zip(a, post)):
            rows["iid"].append(
                compare(p, np.random.default_rng(i).choice(len(p), 1024, p=p))
            )
            for t, k in zip([0, 0.3, 1], list(rows)[1:]):
                rows[k].append(compare(p, sample(obs, sigma, t, i + 5200)))
        d = np.asarray(rows["soft_0.3"])[:, 0] - np.asarray(rows["hard"])[:, 0]
        ci = np.quantile(
            np.random.default_rng(77).choice(d, (5000, len(d))).mean(1), [0.025, 0.975]
        )
        report[str(sigma)] = {
            "averages": {
                k: dict(zip(["tv", "missing_mass", "top_mode_error"], np.mean(v, 0)))
                for k, v in rows.items()
            },
            "soft_minus_hard_tv": [d.mean(), *ci],
        }
        print(sigma, report[str(sigma)])
    return report


def windows(folder, i):
    folder.mkdir(exist_ok=True, parents=True)
    import ijson
    from .ulmshare import load

    path = folder / f"mouse{i}.xz"
    if not path.exists():
        load(folder, i)
    raw = lzma.LZMADecompressor().decompress(path.read_bytes(), max_length=48000000)
    meta = next(ijson.items(io.BytesIO(raw), "metadata"))
    assert meta["frame_rate_hz"] == 1000 and meta["units"] == dict(
        x="mm", z="mm", t="frame"
    )
    groups = {}
    buf = None
    builder = None
    root = "all_tracks.item.tracks.item"
    try:
        for key, event, val in ijson.parse(io.BytesIO(raw), use_float=True):
            if key == "all_tracks.item.buffer_index":
                buf = val
            if key == root and event == "start_map":
                builder = ijson.ObjectBuilder()
            if builder is None:
                continue
            builder.event(event, val)
            if key != root or event != "end_map":
                continue
            t = builder.value
            builder = None
            p = np.array([[v["t"], v["x"], v["z"]] for v in t["p"]], float)
            if len(p) < 11:
                continue
            assert buf is not None
            # Only one complete 11-frame window per released track.
            for j in np.flatnonzero(p[:-10, 0] % 11 == 4):
                w = p[j : j + 11]
                if np.isfinite(w).all() and (np.diff(w[:, 0]) == 1).all():
                    groups.setdefault((buf, w[0, 0]), []).append(w[:, 1:] * 1000)
                    break
    except ijson.common.IncompleteJSONError:
        pass  # the compressed prefix ends mid-record
    out = []
    for rows in groups.values():
        x = np.array(rows)
        if len(x) < 2:
            continue
        start = x[:, 3]
        edges = cKDTree(start).query_pairs(150)
        used = set()
        for a, b in sorted(
            edges, key=lambda uv: (np.linalg.norm(start[uv[0]] - start[uv[1]]), uv)
        ):
            if a in used or b in used:
                continue
            used.update([a, b])
            out.append(x[[a, b]])
    print("mouse", i, len(out))
    return np.stack(out)


def blinded(pairs, seed):
    rng = np.random.default_rng(seed)
    swap = rng.integers(2, size=len(pairs))
    left = pairs[:, :, :4].copy()
    right = pairs[
        np.arange(len(pairs))[:, None], swap[:, None] ^ np.arange(2), 7:
    ].copy()
    return left, right, swap


def evidence(left, right):
    # Symmetric least-squares continuation, four frames between endpoints.
    def diff(x):
        return x[:, 0] - x[:, 1]

    def velocity(x):
        return (x * np.array([-1.5, -0.5, 0.5, 1.5])[None, None, :, None]).sum(2) / 5

    a = diff(left[:, :, -1])
    b = diff(right[:, :, 0])
    u = diff(velocity(left))
    v = diff(velocity(right))
    static = (a * b).sum(1)
    moving = 0.5 * ((a + 4 * u) * b + a * (b - 4 * v)).sum(1)
    return np.column_stack([static, moving]) / 1000


def measured(folder):
    groups = [blinded(windows(folder, i), 3100 + i) for i in range(1, 11)]
    x = [evidence(a, b) for a, b, _ in groups]
    y = [1 - s for _, _, s in groups]
    train = np.concatenate(x[:4])
    truth = np.concatenate(y[:4])

    def loss(w):
        v = train[:, 0] * (1 - w) + train[:, 1] * w
        return ((v > 0) != truth).mean()

    grid = np.linspace(0, 1, 101)
    w = float(grid[np.argmin([loss(q) for q in grid])])
    out = {"mix": w, "counts": list(map(len, x)), "methods": {}}
    for name, alpha in [("position", 0), ("velocity", 1), ("blend", w)]:
        scores = [z[:, 0] * (1 - alpha) + z[:, 1] * alpha for z in x]
        s = np.concatenate(scores[4:6])
        labels = np.concatenate(y[4:6])
        opt = minimize_scalar(
            lambda a: np.logaddexp(0, (1 - 2 * labels) * s * np.exp(a)).mean(),
            bounds=(-8, 8),
            method="bounded",
        )

        def stats(s, t):
            p = expit(s * np.exp(opt.x))
            return dict(
                n=len(t),
                accuracy=((p > 0.5) == t).mean(),
                brier=((p - t) ** 2).mean(),
                high_confidence_error=(
                    (np.maximum(p, 1 - p) > 0.9) & ((p > 0.5) != t)
                ).mean(),
            )

        out["methods"][name] = dict(
            scale=float(np.exp(opt.x)),
            pooled=stats(np.concatenate(scores[6:]), np.concatenate(y[6:])),
            mice=[stats(scores[i], y[i]) for i in range(6, 10)],
        )
    return out


def main(folder):
    OUT.mkdir(parents=True, exist_ok=True)
    s = simulate()
    (OUT / "synthetic.json").write_text(json.dumps(s, indent=2, allow_nan=False) + "\n")
    m = measured(folder)
    print(m)
    (OUT / "tracks.json").write_text(json.dumps(m, indent=2, allow_nan=False) + "\n")


def plot():
    s = json.loads((OUT / "synthetic.json").read_text())
    m = json.loads((OUT / "tracks.json").read_text())
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.8), layout="constrained")
    colors = ["#137776", "#c25526", "#495989"]
    for j, (key, label) in enumerate([("0.12", "Noise 0.12"), ("0.24", "Noise 0.24")]):
        vals = [
            s[key]["averages"][k]["tv"] for k in ["iid", "hard", "soft_0.3", "soft_1"]
        ]
        axs[0].bar(
            np.arange(4) + 0.36 * (j - 0.5),
            vals,
            width=0.36,
            label=label,
            color=colors[j],
        )
    axs[0].set_xticks(range(4), ["Exact draws", "Hard", "Soft 0.3", "Soft 1"])
    axs[0].set(
        ylabel="Total variation to exact posterior",
        title="A   Three bubbles, 1,296 paths",
        ylim=(0, 0.77),
    )
    axs[0].legend(ncol=2, fontsize=8, loc="upper left")
    for j, (k, label) in enumerate(
        zip(["position", "velocity", "blend"], ["Position", "Velocity", "Blend"])
    ):
        v = [round(a["n"] * (1 - a["accuracy"])) for a in m["methods"][k]["mice"]]
        axs[1].bar(
            np.arange(4) + 0.25 * (j - 1), v, width=0.24, label=label, color=colors[j]
        )
    axs[1].set_xticks(
        range(4), [f"Mouse {i+7}\n{n} pairs" for i, n in enumerate(m["counts"][6:])]
    )
    axs[1].set(
        ylabel="Disagreements with released links",
        title="B   Blinded relinking after three frames",
        ylim=(0, 5),
        yticks=range(6),
    )
    axs[1].legend(ncol=3, fontsize=8, loc="upper left")
    for ax in axs:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.15)
    fig.savefig(OUT / "identity.png", dpi=150)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
    plot()
