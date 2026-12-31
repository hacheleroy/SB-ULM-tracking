"""Direct finite-chain training of endpoint probabilities on the source movie."""

from pathlib import Path
import sys, json, tempfile
import numpy as np
import torch
from .splice_fit import load_rows, restore
from .splice_gibbs import build, Bridge, brier
from .retention_law import OUT, read


@torch.no_grad()
def design(net, b):
    x = b["x"]
    score = net(torch.from_numpy(x)).flatten().numpy()
    # Overall temperature, positive link, physical endpoint, visible fraction.
    return np.column_stack([score, x[:, 0], x[:, 1], x[:, 4]]).astype(float)


def row(fn, net, b):
    return (
        b,
        Bridge(fn, b),
        design(net, b),
        -np.log(np.bincount(b["group"])[b["group"]]),
    )


def weights(d, v, offset):
    return np.exp((d @ v + offset).clip(-25, 25))


def risk(rows, v, seed):
    result = []
    for t, (b, sampler, d, offset) in enumerate(rows):
        q, *_ = sampler.sample(weights(d, v, offset), seed + t, -16)
        result.append(brier(b, q))
    return float(np.mean(result))


def tune(rows):
    rng = np.random.default_rng(145)
    mu = np.array([1.0, 0.0, 0.0, 0.0])
    sd = np.array([0.28, 0.6, 0.55, 0.5])
    history = [dict(theta=mu.tolist(), dev=risk(rows[31:], mu, 1450000))]
    for it in range(5):
        v = np.vstack([mu, rng.normal(mu, sd, (11, 4))]).clip(-3, 3)
        v[:, 0] = v[:, 0].clip(0.25, 2.5)
        score = [risk(rows[:30], a, 1451000 + it * 100) for a in v]
        elite = v[np.argsort(score)[:4]]
        mu = elite.mean(0)
        sd = elite.std(0).clip(0.05)
        history.append(
            dict(
                theta=mu.tolist(),
                dev=risk(rows[31:], mu, 1450000),
                best_train=min(score),
            )
        )
        print(it, history[-1], flush=True)
    return dict(history=history, theta=min(history, key=lambda x: x["dev"])["theta"])


def main(cache):
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory() as tmp:
        fn = build(tmp)
        out = {}
        for k in (1, 2):
            net = restore(read("splice_fit")[str(k)]["weights"])
            rows = [row(fn, net, b) for b in load_rows(cache, k)]
            out[k] = tune(rows)
            del rows
    (OUT / "splice_tune.json").write_text(json.dumps(out) + "\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
