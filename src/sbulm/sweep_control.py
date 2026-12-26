"""Double localization noise without changing either the filter or learned weights."""

import sys, json
from pathlib import Path
import numpy as np
import torch
from .learned_sweep import (
    OUT,
    phases,
    simulate,
    paths,
    evaluate,
    correct,
    interval,
    smooth,
)


def main(folder):
    ref = json.loads((OUT / "learned_sweep.json").read_text())
    w = torch.Tensor(ref["weights"])
    theta = torch.Tensor(
        json.loads((OUT / "returns.json").read_text())["coefficients"]["Bridge IQ"]
    )
    # Gaussian 2-D innovation, determinant and a phase penalty scaled by gap.
    gaussian = torch.tensor([0.5, 0.5, 1.0, 6.66, 0.5])
    rows = {}
    for m in (14, 15, 16):
        iq, info = phases(np.load(folder / f"iq{m}.npy"), 3)
        row = {"phase": info}
        row["Original"] = ref["scores"][f"{m}_128"]
        obs, vis, ids = simulate(12000 + m * 200 + 128, 32, 128, iq)
        noise = torch.randn(
            obs[..., :2].shape, generator=torch.Generator().manual_seed(882 + m)
        )
        obs[..., :2] += vis[..., None] * noise * (0.065 * np.sqrt(3))
        h = paths(obs, vis, theta)
        comp = {}
        for name, method in [
            ("Gaussian", lambda: correct(obs, vis, h, gaussian)),
            ("Learned", lambda: correct(obs, vis, h, w)),
            ("Fixed", lambda: smooth(obs, vis, h)[1]),
        ]:
            stats, sc = evaluate(method(), vis, ids)
            if name == "Gaussian":
                base = sc
            if name == "Learned":
                stats["accuracy_brier_delta95_vs_gaussian"] = interval(sc, base)
            comp[name] = stats
            print(m, name, stats["final_accuracy"], stats["final_brier"], flush=True)
        row["Double noise"] = comp
        rows[m] = row
    (OUT / "sweep_control.json").write_text(
        json.dumps(rows, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
