"""Cache 96 beamformed frames from ULMShare acquisition 1 for three more mice."""

from pathlib import Path
import sys
import numpy as np
from .mouse_iq import read, SIZES

EXTRA = {14: 174948607146, 15: 176008012238, 16: 168130494362}


def main(folder):
    SIZES.update(EXTRA)
    for mouse in EXTRA:
        file = folder / f"iq{mouse}.npy"
        if not file.exists():
            movie = read(mouse, folder)
            assert movie.shape == (200, 200, 96) and np.isfinite(movie).all()
            np.save(file, movie)
        print(file, flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
