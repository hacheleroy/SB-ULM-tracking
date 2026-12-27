"""ULMShare acquisition 1, first 96 frames, mice 17 to 19 (Rauby et al.)."""

from pathlib import Path
import sys
import numpy as np
from .mouse_iq import SIZES, read


def main(folder):
    sizes = {17: 168380169002, 18: 178213661194, 19: 183202428242}
    SIZES.update(sizes)
    for i in sizes:
        file = folder / f"iq{i}.npy"
        if not file.exists():
            q = read(i, folder)
            assert q.shape == (200, 200, 96) and np.isfinite(q).all()
            np.save(file, q)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
