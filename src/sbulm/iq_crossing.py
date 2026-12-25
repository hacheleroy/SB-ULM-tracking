"""Small exact IQ-to-trajectory posterior for two overlapping bubbles."""

from itertools import product
from pathlib import Path
import json
import numpy as np
from scipy.special import softmax
import matplotlib.pyplot as plt

OUT = Path("results/iq_crossing")
T = np.arange(-4, 5)
CASES = np.array(list(product([0, 1], range(-2, 3), range(-2, 3))))
NOISE = 0.5


def templates():
    # The outgoing detection set is identical under the two link permutations.
    z, x = np.mgrid[-5:6, -7:8]
    pos = []
    for swap, left, right in CASES:
        s = np.where((T > 0) & bool(swap), -1.0, 1.0)
        y = np.where(T < 0, left, right) * 0.35 * np.sin(np.pi * abs(T) / 4)
        one = np.stack([s * abs(T) * 1.1, s * y], -1)
        pos.append(np.stack([one, -one], 1))
    pos = np.array(pos)
    xx, zz = pos[..., 0, None, None], pos[..., 1, None, None]
    g = np.exp(-0.5 * ((x - xx) ** 2 / 1.3**2 + (z - zz) ** 2 / 0.85**2)).reshape(
        len(pos), len(T), 2, -1
    )
    return pos, g / np.linalg.norm(g, axis=-1, keepdims=True)


def covariance(r):
    return np.kron(r ** abs(T[:, None] - T), np.eye(2))


def simulate(g, ids, r, seed):
    rng = np.random.default_rng(seed)

    def cn(shape):
        return (rng.normal(size=shape) + 1j * rng.normal(size=shape)) / np.sqrt(2)

    a = cn((len(ids), 18)) @ np.linalg.cholesky(covariance(r)).T
    return np.einsum("ntb,ntbp->ntp", a.reshape(-1, 9, 2), g[ids]) + NOISE * cn(
        (len(ids), 9, g.shape[-1])
    )


def posterior(g, y, r):
    # Proper complex Gaussian amplitudes integrated out using the determinant lemma.
    cov = covariance(r)
    eye = np.eye(len(T))
    gram = np.einsum("htbp,htcp,ts->htbsc", g, g, eye).reshape(len(g), 18, 18)
    k = np.linalg.inv(cov) + gram / NOISE**2
    z = (
        np.einsum("htbp,ntp->hntb", g, y, optimize=True).reshape(len(g), len(y), 18)
        / NOISE**2
    )
    score = (z.conj() * (z @ np.linalg.inv(k))).sum(-1).real - np.linalg.slogdet(k)[1][
        :, None
    ]
    return softmax(score.T, axis=1)


def evaluate(p, ids, pos):
    prob = p[:, CASES[:, 0] == 1].sum(1)
    lab = CASES[ids, 0]
    mean = (p @ pos.reshape(len(pos), -1)).reshape(pos[ids].shape)
    rmse = np.sqrt(((mean - pos[ids]) ** 2).sum(-1).mean())
    include = np.logical_or(
        np.where(lab == 1, prob, 1 - prob) > 0.1, np.maximum(prob, 1 - prob) < 0.9
    )
    return dict(
        brier=float(np.mean((prob - lab) ** 2)),
        accuracy=float(
            np.mean(np.where(abs(prob - 0.5) < 1e-8, 0.5, (prob > 0.5) == lab))
        ),
        confident=float(np.mean(np.maximum(prob, 1 - prob) >= 0.9)),
        coverage=float(include.mean()),
        trajectory_rmse_px=float(rmse),
    )


def main():
    pos, g = templates()
    rows = {}
    ids = np.random.default_rng(832).integers(len(g), size=512)
    for i, r in enumerate([0.0, 0.5, 0.85, 0.98]):
        y = simulate(g, ids, r, 5196 + i)
        rows[r] = {}
        for name, f in [("independent", 0.0), ("persistent", 0.98), ("matched", r)]:
            p = posterior(g, y, f)
            rows[r][name] = evaluate(p, ids, pos)
        print(r, rows[r])
    OUT.mkdir(exist_ok=True, parents=True)
    (OUT / "metrics.json").write_text(
        json.dumps(rows, indent=2, allow_nan=False) + "\n"
    )
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.55), layout="constrained")
    # First realization at 0.98. Display a depth projection and corresponding x traces.
    a = ax[0]
    a.imshow(
        abs(y[0].reshape(9, 11, 15)).max(1).T,
        origin="lower",
        extent=(-4.5, 4.5, -7.5, 7.5),
        cmap="magma",
        aspect="auto",
    )
    rng = np.random.default_rng(47)
    draws = rng.choice(len(g), 50, p=p[0])
    for h in draws:
        a.plot(T, pos[h, :, 0, 0], c="cyan", alpha=0.14, lw=1)
    a.set(
        title="A   One IQ crossing",
        ylabel="Lateral position (px)",
        xlabel="Frame relative to overlap",
    )
    for j, (k, title, label) in enumerate(
        [
            ("brier", "B   Identity uncertainty", "Binary Brier score"),
            ("trajectory_rmse_px", "C   Path error", "Position RMSE (px)"),
        ],
        1,
    ):
        for name, c in zip(
            ["independent", "persistent", "matched"], ["#64788b", "#c55036", "#006d77"]
        ):
            ax[j].plot(
                list(rows),
                [rows[r][name][k] for r in rows],
                ".-",
                color=c,
                label=name,
                ms=8,
            )
        ax[j].set(
            title=title,
            ylabel=label,
            xlabel="True lag-one IQ correlation",
            xticks=list(rows),
        )
        ax[j].spines[["top", "right"]].set_visible(False)
    ax[1].legend(fontsize=8)
    fig.savefig(OUT / "crossing.png", dpi=165)


if __name__ == "__main__":
    main()
