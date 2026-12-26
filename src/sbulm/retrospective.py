"""Two-sided tracklet stitching on draws from the eight-target IQ bridge."""

import json, sys
from pathlib import Path
import numpy as np
import torch
import matplotlib.pyplot as plt
from .long_crowd import OUT, N, initial, update, phases, simulate, paths, score


def reorder(state, idx):
    return tuple(
        x.gather(1, idx if x.ndim == 2 else idx[..., None].expand_as(x)) for x in state
    )


def costs(left, right):
    # Compare predicted locations from both sides at the midpoint of the gap.
    x, v, a = left
    y, w, b = right
    d = a[:, :, None] + b[:, None, :] - 1
    diff = y[:, None, :, :2] - x[:, :, None, :2]
    error = diff - 0.5 * d[..., None] * (v[:, :, None] - w[:, None])
    curvature = (v[:, :, None] + w[:, None]).square().sum(-1)
    phase = 1 - (x[:, :, None, 2] - y[:, None, :, 2]).cos()
    return (
        0.5 * error.square().sum(-1) / (0.012 + 0.003 * d.square())
        + 0.5 * curvature / (0.015 + 0.002 * d.square())
        + 6.66 * phase / d
    )


def swap(cost, current, threshold):
    # current maps original suffix slots to the current prefix slots.
    # Choose at most one exchange per cut, with a conservative score margin.
    m = cost.gather(1, current[:, :, None].expand_as(cost))
    diag = m.diagonal(dim1=1, dim2=2)
    gain = diag[:, :, None] + diag[:, None, :] - m - m.transpose(1, 2)
    value, pair = gain.flatten(1).max(1)
    i, j = pair // N, pair % N
    p = torch.arange(N).expand_as(current).clone()
    r = torch.arange(len(p))
    p[r, i] = j
    p[r, j] = i
    return torch.where((value > threshold)[:, None], current.gather(1, p), current)


def sweep(obs, vis, hist, threshold=2.0):
    b, T, c, n = hist.shape
    repeat = lambda x: x.repeat_interleave(c, 0)
    h = hist.transpose(0, 1).reshape(T, b * c, n)
    step = lambda state, t, links: update(
        *state, repeat(obs[:, t]), repeat(vis[:, t]), links
    )
    # Construct backward summaries in original slot coordinates.
    s = reorder(initial(repeat(obs[:, -1])), h[-1].argsort(1))
    right = [None] * (T - 1) + [s]
    for t in range(T - 2, 0, -1):
        right[t] = step(right[t + 1], t, h[t])
    left = reorder(initial(repeat(obs[:, 0])), h[0].argsort(1))
    current = torch.arange(n).expand(b * c, n)
    history = [h[0]]
    for t in range(1, T):
        current = swap(costs(left, right[t]), current, threshold)
        a = current.gather(1, h[t])
        history.append(a)
        left = step(left, t, a)
    return torch.stack(history, 1).reshape(b, c, T, n).transpose(1, 2)


def anchor(h):
    # The first detection order defines identity. A reverse pass can relabel slots.
    p = h[:, 0].argsort(-1)
    return p[:, None].expand_as(h).gather(3, h)


def smooth(obs, vis, h):
    f = sweep(obs, vis, h)
    r = sweep(obs.flip(1), vis.flip(1), f.flip(1))
    return f, anchor(r.flip(1))


def endpoint(h, ids):
    labels = torch.nn.functional.one_hot(h[:, -1], N).sum(1).argmax(-1)
    return (labels == ids[:, -1]).numpy()


def summarize(histories, vis, ids):
    ref = endpoint(histories["Forward"], ids)
    ix = np.random.default_rng(42).integers(len(ref), size=(4000, len(ref)))
    cell = {}
    for name, h in histories.items():
        stats = score(h, vis, ids)
        stats.pop("scene_accuracy")
        ok = endpoint(h, ids)
        diff = (ok.astype(float) - ref).mean(1)
        stats.update(
            fixed=int((ok & ~ref).sum()),
            lost=int((~ok & ref).sum()),
            delta95=np.quantile(diff[ix].mean(1), [0.025, 0.975]).tolist(),
        )
        cell[name] = stats
    return cell


def main(folder):
    old = json.loads((OUT / "returns.json").read_text())
    theta = torch.Tensor(old["coefficients"]["Bridge IQ"])
    results = {}
    for m in (11, 12):
        pool = phases(np.load(folder / f"iq{m}.npy"), 3)[0]
        for T in (64, 128):
            obs, vis, ids = simulate(12000 + m * 200 + T, 32, T, pool)
            h = paths(obs, vis, theta)
            f, s = smooth(obs, vis, h)
            key = f"{m}_{T}"
            cell = summarize({"Forward": h, "One sweep": f, "Two sweeps": s}, vis, ids)
            assert np.isclose(
                cell["Forward"]["final_accuracy"],
                old["scores"][key]["Bridge IQ"]["final_accuracy"],
            )
            results[key] = cell
            print(key, cell, flush=True)
    (OUT / "retrospective.json").write_text(
        json.dumps(results, indent=2, allow_nan=False) + "\n"
    )
    fig, ax = plt.subplots(1, 3, figsize=(10.5, 3.8), layout="constrained")
    for axis, metric, title in zip(
        ax,
        ["final_accuracy", "final_brier"],
        ["A   Final identity accuracy", "B   Final Brier score"],
    ):
        for i, (name, col) in enumerate(zip(cell, ["#8195ae", "#cd7438", "#087971"])):
            axis.bar(
                np.arange(4) + 0.25 * (i - 1),
                [v[name][metric] for v in results.values()],
                0.24,
                label=name,
                color=col,
            )
        axis.set_title(title)
        axis.axhline(0.125 if metric == "final_accuracy" else 0.875, color=".3", ls=":")
    for i, (key, c) in enumerate([("fixed", "#087971"), ("lost", "#b65434")]):
        bars = ax[2].bar(
            np.arange(4) + 0.34 * (i - 0.5),
            [v["Two sweeps"][key] for v in results.values()],
            0.33,
            label=key.title(),
            color=c,
        )
        ax[2].bar_label(bars, fontsize=8)
    ax[2].set_title("C   Endpoint changes / 256")
    ax[2].set_ylim(0, ax[2].get_ylim()[1] * 1.3)
    for axis in ax:
        axis.set_xticks(np.arange(4), ["64", "128", "64", "128"])
        axis.set_xlabel("Mouse 11            Mouse 12\nFrames")
        axis.spines[["top", "right"]].set_visible(False)
    fig.legend(
        *ax[0].get_legend_handles_labels(),
        loc="outside lower left",
        ncols=3,
        frameon=False,
    )
    fig.legend(
        *ax[2].get_legend_handles_labels(),
        loc="outside lower right",
        ncols=2,
        frameon=False,
    )
    fig.savefig(OUT / "retrospective.png", dpi=150)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
