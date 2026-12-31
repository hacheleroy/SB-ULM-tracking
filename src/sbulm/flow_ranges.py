"""Read-only cached ranges from Open-H-RF Resolve Stroke, phantom_flow."""

from pathlib import Path
from .mouse_iq import RangeReader


class PhantomReader(RangeReader):
    def __init__(self, folder):
        self.url = (
            "https://huggingface.co/datasets/nvidia/Open-H-RF/resolve/main/"
            "resolvestroke/phantom_flow/phantom_flow.hdf5"
        )
        self.size = 5250744320
        self.pos = 0
        self.path = Path(folder)
        self.path.mkdir(exist_ok=True, parents=True)
