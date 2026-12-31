"""Exact contraction over future forbidden choices, including dense shared-miss cases."""

import numpy as np


def contract(blocks, weights, limit=100000):
    # Each distinct mask suffix has the same possible completions. Merge prefixes
    # with that suffix without discarding probability. uint16 per anchor.
    n, m = weights.shape
    if m > 16 or blocks.shape != (n, m, n) or not np.all(weights >= 0):
        raise ValueError("invalid domain")
    # Pack future restrictions in one Python integer (little-endian lanes).
    rule = [
        [int.from_bytes(row[i + 1 :].astype("<u2").tobytes(), "little") for row in b]
        for i, b in enumerate(blocks)
    ]
    layers = []
    states = [0]
    totals = [1.0]
    sizes = []
    for i in range(n):
        index = {}
        layer = []
        after = []
        sizes.append(len(states))
        for r, mask in enumerate(states):
            nxt = mask >> 16
            for a in range(m):
                if mask >> a & 1 or weights[i, a] == 0:
                    continue
                dest = nxt | rule[i][a]
                j = index.get(dest)
                if j is None:
                    j = len(index)
                    if j >= limit:
                        raise OverflowError("frontier state limit")
                    index[dest] = j
                    after.append(0.0)
                mass = totals[r] * weights[i, a]
                after[j] += mass
                layer.append((r, a, j, mass))
        if not after:
            raise ValueError("zero mass")
        layers.append(np.asarray(layer))
        states = list(index)
        totals = after
    z = totals[0]
    back = np.ones(1)
    probs = np.zeros_like(weights, dtype=float)
    for i in reversed(range(n)):
        r, a, j = layers[i][:, :3].astype(int).T
        probs[i] = np.bincount(a, weights=layers[i][:, 3] * back[j], minlength=m) / z
        back = np.bincount(r, weights=weights[i, a] * back[j], minlength=sizes[i])
    return z, probs, sizes
