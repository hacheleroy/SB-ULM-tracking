"""Separate rejecting a physical link from generating a replacement."""

from pathlib import Path
import json, sys, tempfile
import numpy as np
import torch
from .splice_tune import weights, row
from .splice_fit import restore, load_rows
from .splice_gibbs import build, decode
from .splice_study import valid_sample
from .retention_law import read, OUT


def counts(z, y):
    return [int(((z == y) & (y >= 0)).sum()), int((z >= 0).sum()), int((y >= 0).sum())]


def audit(b, q, cut):
    mask = b["physical"]
    y = b["y"][:, -1]
    end = decode(b, q, cut)
    keep = q.copy()
    keep[~mask] = 0
    restricted = decode(b, keep, cut)
    old = np.full_like(end, -1)
    old[b["src"][mask]] = b["dest"][mask]
    # Classify a replacement using the previous decision for this anchor.
    good = (end == y) & (y >= 0) & (end != old)
    return dict(
        base=counts(old, y),
        restricted=counts(restricted, y),
        all=counts(end, y),
        added=int((good & (old < 0)).sum()),
        replaced=int((good & (old >= 0)).sum()),
    )


def collect(cache, k, fn):
    source = str(3 - k)
    net = restore(read("splice_fit")[source]["weights"])
    theta = read("splice_tune")[source]["theta"]
    cut = read("splice_from_" + source)["cut"]
    out = []
    for j, b in enumerate(load_rows(cache, k)):
        _, s, d, offset = row(fn, net, b)
        w = weights(d, theta, offset)
        y = b["y"]
        ref = np.where(y >= 0, y + b["off"][4:12], -1)
        with np.load(cache / f"{k}_{12*j}.npz") as data:
            baseline = counts(data["f"][:, 4:11], ref[:, :7])
        qs = []
        interiors = []
        for rep in range(4):
            q, idx, *_ = s.sample(w, 14599000 + 100 * j + rep, -64)
            qs.append(q)
            draw = valid_sample(b, idx) - 1
            interiors.append(counts(draw[:, :7], ref[:, :7]))
        out.append(
            dict(
                k=k,
                start=12 * j,
                **audit(b, np.mean(qs, axis=0), cut),
                physical_mid=baseline,
                sampled_mid=np.mean(interiors, axis=0).tolist(),
            )
        )
    return out


def main(cache):
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory() as tmp:
        fn = build(tmp)
        d = sum([collect(cache, k, fn) for k in [1, 2]], [])
    (OUT / "splice_audit.json").write_text(json.dumps(d) + "\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
