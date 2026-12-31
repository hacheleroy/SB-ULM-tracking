"""Post hoc, equal-size geometry control with the same frozen network."""

import sys, json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import torch
from .expanded_generator import encode, load, predict, scenes, TEST, OUT, read, acquire
from .expanded_study import evaluate


def run(args):
    root, k = args
    torch.set_num_threads(1)
    net = load(1)
    rows = []
    for meta, seeds, f, obs, y, _, missing in scenes(root, [k], 4, True):
        seed = 13800000 + k * 10000 + 100 * meta["n"] + 2 * meta["u"]
        scores = {}
        for key, d, bend in [("dense", 96, 0.0), ("arcs", 32, 0.12)]:
            model = predict(net, encode(seeds, f, obs, d, bend))
            assert model[0].shape[1] == 193
            scores[key] = evaluate(model, y[:, -1], missing, seed)
        rows.append(dict(**meta, scores=scores))
    print(k, flush=True)
    return rows


def main(root):
    with ProcessPoolExecutor(max_workers=5) as p:
        rows = sum(p.map(run, [(root, k) for k in TEST]), [])
    for row, ref in zip(rows, read("expanded_shift"), strict=True):
        assert all(row[key] == ref[key] for key in ["k", "n", "u", "turn", "tile"])
    (OUT / "turn_control.json").write_text(json.dumps(rows) + "\n")


if __name__ == "__main__":
    root = Path(sys.argv[1])
    acquire(root)
    main(root)
