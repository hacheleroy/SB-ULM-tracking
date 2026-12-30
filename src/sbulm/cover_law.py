"""Learn a normalized law over complete path covers using repeat-chain variance."""

from pathlib import Path
import tempfile, time, json, sys
import torch
from torch import nn
import numpy as np
import matplotlib.pyplot as plt
from .coherent_control import (
    OUT,
    compile_control,
    terms,
    inputs,
    sample,
    incidence,
    load_net,
    reconcile,
    coefficients,
    violations,
    measured,
    learn,
    encode,
    matrix,
    mode,
    train_detector,
    movies,
    track,
    teachers,
    fit,
)


def features(h, v, lag):
    # h contains only nonconstant pairs. Controls are Gibbs changes in
    # co-membership, not target probabilities or projected weights.
    a = h - h.mean(0)
    gram = a @ a.T
    scale = max(gram.trace() / len(a), 1.0)
    x = []
    for keep in [lag < 8, lag >= 8]:
        x.extend([a[:, keep] @ c[keep] for c in v])
    return torch.Tensor(np.column_stack(x) * len(a) / scale), torch.Tensor(gram / scale)


class Law(nn.Module):
    """Permutation equivariant message passing on the set of covers."""

    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList(
            [
                nn.Sequential(nn.Linear(6, 16), nn.SiLU(), nn.Linear(16, 1))
                for _ in range(4)
            ]
        )

    def forward(self, x, g):
        q = torch.zeros_like(x[..., :1])
        for layer in self.layers:
            message = g @ (q.softmax(-2) * q.shape[-2] - 1)
            q = q + layer(torch.cat((x, q, message), -1))
        return q.squeeze(-1).softmax(-1)


def train(groups):
    torch.manual_seed(761)
    model = Law()
    x, g, loss_matrix = map(torch.stack, zip(*groups))
    opt = torch.optim.AdamW(model.parameters(), lr=0.009)
    history = []
    for step in range(240):
        w = model(x, g)
        # Compare each run to the average of all runs. Auxiliary anchor
        # at the long-chain reference penalizes consistent bias.
        eye = torch.eye(w.shape[1])
        centered = eye - eye.mean(0)
        diff = (centered[None, :, :, None] * w[:, None]).flatten(2)
        avg = w.flatten(1) / w.shape[1]
        variance = ((diff @ loss_matrix) * diff).sum(-1).mean()
        bias = ((avg[:, None] @ loss_matrix).squeeze(1) * avg).sum(1).mean()
        loss = variance + 2 * bias + 0.001 * ((w * w.shape[-1] - 1) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 20 == 0:
            history.append([step, float(variance.detach()), float(bias.detach())])
    return model.eval(), history


def run(root, detector, event, net, rows):
    selector = learn([r for r in rows if r[0] == 10])
    cv = load_net()
    result = []
    groups = []
    clock = lambda: time.process_time() * 1000
    with tempfile.TemporaryDirectory() as folder:
        fn = compile_control(folder)
        for mouse in [10, 11, 12]:
            for k, case in measured(root, mouse, detector):
                z = matrix(encode(event, case)[0])
                t = case[1][0].astype(int)
                n = len(z)
                ids, x = inputs(z, t)
                lag = t[ids[1]] - t[ids[0]]
                far = lag >= 8
                seed = mouse * 100000 + k * 100
                start = mode(z)
                ref = np.mean(
                    [
                        incidence(
                            sample(
                                net, selector, z, init, seed + j, j, 131072, 256, 32768
                            ),
                            t,
                            ids,
                        ).mean(0)
                        for j, init in enumerate((start, np.full(n, n)))
                    ],
                    0,
                )
                data = dict(mouse=mouse, tile=k, n=n)
                vals = {tag: [] for tag in ["Raw", "Projection", "Direct"]}
                times = {tag: [] for tag in vals}
                conc = []
                records = []
                for r in range(10 if mouse == 10 else 6):
                    tick = clock()
                    s = sample(net, selector, z, start, seed + 20 + r, 1, 14336, 128)
                    common = clock() - tick
                    tick = clock()
                    v = terms(fn, z, s, t)[:, ids[0], ids[1]]
                    base = common + clock() - tick
                    tick = clock()
                    raw = v[0]
                    active = (raw > 0) & (raw < 1)
                    h = incidence(s, t, tuple(i[active] for i in ids)).astype(float)
                    pair = features(h, v[1:, active], lag[active])
                    if mouse == 10:
                        records.append((*pair, incidence(s, t, ids)[:, far]))
                        continue
                    with torch.no_grad():
                        w = model(*pair).double().numpy()
                    w /= w.sum()
                    direct = raw.copy()
                    direct[active] = w @ h
                    times["Direct"].append(base + clock() - tick)
                    tick = clock()
                    signed = raw + (
                        coefficients(cv, x, False).detach().numpy() * v[1:].T
                    ).sum(1)
                    proj = reconcile(s, t, ids, raw, signed)[0]
                    times["Projection"].append(base + clock() - tick)
                    tick = clock()
                    full = incidence(s, t, ids)
                    freq = full.mean(0)
                    times["Raw"].append(common + clock() - tick)
                    np.testing.assert_allclose(w @ full, direct, atol=1.0e-10)
                    assert w.min() >= 0 and violations(direct, ids, t) == (0, 0)
                    conc.append(float(1 / (w @ w)))
                    for key, u in zip(vals, [freq, proj, direct]):
                        vals[key].append(u)
                if mouse == 10:
                    a, b, H = zip(*records)
                    H = np.concatenate(H)
                    active = H.any(0) & ~H.all(0)
                    residual = H[:, active] - ref[far][active]
                    m = residual @ residual.T
                    groups.append(
                        (
                            torch.stack(a),
                            torch.stack(b),
                            torch.Tensor(m / max(m.diagonal().mean(), 1)),
                        )
                    )
                    print("train", k, flush=True)
                    continue
                for tag, a in vals.items():
                    a = np.stack(a)
                    err = (a - ref) ** 2
                    data[tag] = dict(
                        long=float(err[:, far].sum(1).mean() / n),
                        pair=float(err.sum(1).mean() / n),
                        variance=float(a[:, far].var(0, ddof=1).sum() / n),
                        cpu=times[tag],
                    )
                data["concentration"] = conc
                print(
                    mouse, k, [round(data[tag]["long"], 6) for tag in vals], flush=True
                )
                result.append(data)
            if mouse == 10:
                model, history = train(groups)
                print(history, flush=True)
    obj = dict(
        rows=result,
        history=history,
        weights={k: v.tolist() for k, v in model.state_dict().items()},
    )
    (OUT / "cover_law.json").write_text(json.dumps(obj, allow_nan=False))
    plot(result)


def plot(rows):
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.8), layout="constrained")
    for j, (tag, c) in enumerate(
        zip(["Raw", "Projection", "Direct"], ["#687b9a", "#b47648", "#007867"])
    ):
        for b, key, title in zip(
            ax,
            ["long", "variance", "cpu"],
            ["Long-range error", "Repeat variance", "Median CPU (ms)"],
        ):
            vals = [
                (np.median if key == "cpu" else np.mean)(
                    [r[tag][key] for r in rows if r["mouse"] == m]
                )
                for m in [11, 12]
            ]
            b.bar(np.arange(2) + 0.24 * (j - 1), vals, 0.23, color=c, label=tag)
            b.set(xticks=range(2), xticklabels=["Mouse 11", "Mouse 12"], title=title)
            b.spines[["top", "right"]].set_visible(False)
    fig.legend(
        *ax[0].get_legend_handles_labels(),
        loc="outside lower center",
        ncol=3,
        frameon=False
    )
    fig.savefig(OUT / "cover_law.png", dpi=150)


if __name__ == "__main__":
    torch.set_num_threads(1)
    root = Path(sys.argv[1])
    detector = train_detector(movies(track(np.load(root / "iq10.npy")), 320, 630))
    event = fit(root, detector)
    run(root, detector, event, *teachers(root, detector, event))
