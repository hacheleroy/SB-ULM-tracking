"""Additional independent IQ source for the fixed 128-frame tracker."""

from pathlib import Path
import sys, json
import torch
import numpy as np
from .mouse_iq import SIZES, read
from .retrospective import OUT, phases, simulate, paths, smooth, summarize


def main(folder):
    folder.mkdir(exist_ok=True, parents=True)
    file = folder / "iq13.npy"
    if not file.exists():
        SIZES[13] = 178576812389
        np.save(file, read(13, folder))
    pool, info = phases(np.load(file), 3)
    print(info, flush=True)
    theta = torch.Tensor(
        json.loads((OUT / "returns.json").read_text())["coefficients"]["Bridge IQ"]
    )
    obs, vis, ids = simulate(12000 + 13 * 200 + 128, 32, 128, pool)
    h = paths(obs, vis, theta)
    f, r = smooth(obs, vis, h)
    scores = summarize({"Forward": h, "One sweep": f, "Two sweeps": r}, vis, ids)
    print(scores)
    (OUT / "heldout13.json").write_text(
        json.dumps(dict(phase=info, scores=scores), indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
