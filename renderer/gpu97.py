from model96 import GPU as Scalar, root
import numpy as np


class GPU(Scalar):
    def __init__(self, mode):
        if mode in ("full", "lut", "fp32", "corrected32"):
            super().__init__(
                {"fp32": "neural", "corrected32": "corrected"}.get(mode, mode)
            )
            return
        if mode == "corrected":
            super().__init__("corrected")
            extra = self.steps[1:]
            self.steps = []
        else:
            extra = []
        import cupy as cp

        self.cp = cp
        w = np.load(root / "net96.npy")
        geom = w[:960].reshape(96, 10)
        data = np.concatenate(
            [geom[:, :8].astype("e").view("f").ravel(), geom[:, 8:].ravel(), w[960:]]
        )
        k = cp.RawKernel((root / "tensor97.cu").read_text(), "tensor")
        k.compile()
        self.steps = [(k, cp.asarray(data), 0.5)] + extra

    def call(self, x, q, y, phase):
        if len(x) % len(q) or (len(q) > 1 and (len(x) // len(q)) % 16):
            raise ValueError("Tensor batches require 16-aligned fixture boundaries")
        for k, m, s in self.steps:
            width = int(256 * s)
            k(
                ((len(y) + width - 1) // width,),
                (256,),
                (
                    x,
                    q,
                    m,
                    y,
                    np.int32(len(y)),
                    np.int32(phase),
                    np.int32(len(x) // len(q)),
                ),
            )
