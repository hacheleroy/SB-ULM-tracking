"""Compare the same learned path samplers at fixed continuation logits."""

import json, sys
from pathlib import Path
import torch
from .path_decoder import scenes, TEST, model, evaluate, acquire
from .retention_law import read, OUT


def control(root):
    torch.set_num_threads(1)
    data = read("path_decoder")
    models = {}
    for ch in [3, 4, 6]:
        net = model(ch)
        net.load_state_dict(
            {k: torch.tensor(v) for k, v in data["models"][str(ch)]["weights"].items()}
        )
        models[ch] = net
    rows = {}
    for k in TEST:
        stats = evaluate(
            scenes(root, k, 64), models, {ch: [-1, 0] for ch in models}, k, 48
        )
        rows[k] = {
            str(ch) + "_" + str(b): z for ch, u in stats.items() for b, z in u.items()
        }
        print(k, flush=True)
    (OUT / "path_controls.json").write_text(json.dumps(rows) + "\n")


if __name__ == "__main__":
    root = Path(sys.argv[1])
    acquire(root)
    control(root)
