import itertools, tempfile, unittest
import numpy as np
import torch
from sbulm.crowd_transport import (
    compile_sampler,
    teacher,
    movie,
    links,
    paths,
    edges,
    geometry,
    flow,
    model,
)


class Transport(unittest.TestCase):
    def test_exact_pair(self):
        y = movie(2, 555, T=5) * 0.11
        H = np.array(
            [[[s, 1 - s] for s in a] for a in itertools.product(range(2), repeat=4)]
        )
        x = y[np.arange(5)[:, None], paths(H)]
        energy = sum(
            0.5 * ((np.diff(x, n=k, axis=1) / s) ** 2).sum((1, 2, 3))
            for k, s in [(1, 0.16), (2, 0.096)]
        )
        p = np.exp(energy.min() - energy)
        with tempfile.TemporaryDirectory() as d:
            h = teacher(compile_sampler(d), y, 1, 1, 0, 20000, 1)[0]
        counts = np.bincount(h[:, :, 0] @ np.array([8, 4, 2, 1]), minlength=16)
        np.testing.assert_allclose(counts / len(h), p / p.sum(), atol=0.014)

    def test_relabel(self):
        y = movie(9, 124, 7)
        r = np.random.default_rng(42)
        h = r.random((6, 9)).argsort(-1)
        p = r.random((7, 9)).argsort(-1)
        a, b = p[:-1, :, None], p[1:, None, :]
        s = np.arange(6)[:, None, None]
        q = np.eye(9)[h][s, a, b].argmax(-1)
        net = model()

        def out(y, h):
            return (
                net(
                    edges(
                        geometry(torch.Tensor(y[None])),
                        torch.tensor(h[None]),
                        torch.tensor(0.5),
                    )
                )
                .detach()
                .numpy()[0, ..., 0]
            )

        np.testing.assert_allclose(
            out(y, h)[s, a, b], out(y[np.arange(7)[:, None], p], q), atol=2e-5
        )

    def test_bijections(self):
        for n in (8, 11, 16):
            h = flow(model(), movie(n, n, 5), 33, count=3)
            np.testing.assert_array_equal(links(paths(h)), h)
            self.assertTrue(np.all(np.sort(h, -1) == np.arange(n)))
