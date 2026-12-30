"""Leave-centre-out conditional IQ likelihood for competing gap hypotheses."""

import json
import numpy as np
import torch
from torch import nn
from . import fragment_movies as fm, blind_field as blind
from .bridge_transfer import OUT

# A sparse spatial ring and two outer neighbours in slow time.
RING = np.array(
    [(0, 0, 0), (0, 2, 0), (0, -2, 0), (0, 0, 2), (0, 0, -2), (-2, 0, 0), (2, 0, 0)]
)


class Echo(nn.Module):
    def __init__(self):
        super().__init__()
        self.coef = nn.Parameter(torch.zeros(6, 3, 2))
        self.scale = nn.Sequential(nn.Linear(6, 12), nn.SiLU(), nn.Linear(12, 6))
        with torch.no_grad():
            self.coef[:, 1, 0] = 1 / 6
            self.coef[4:, 2, 0] = 0.5

    def forward(self, x):
        z = x[:, 1:]
        logits, lv = self.scale(z.abs().log1p()).chunk(2, 1)
        mu = z @ torch.view_as_complex(self.coef)
        return -blind.loss((logits.log_softmax(1), mu, lv.clamp(-6, 9)), x[:, 0])


def fit(field):
    """Input is a preprocessed IQ prefix without detections or track labels."""
    torch.manual_seed(108)
    rng = np.random.default_rng(109)
    t, z, x = [rng.integers(2, n - 2, 48000) for n in field.shape]
    obs = np.stack([field[t + a, z + b, x + c] for a, b, c in RING], 1)
    net = Echo()
    opt = torch.optim.AdamW(net.parameters(), lr=0.022)
    v = torch.tensor(obs, dtype=torch.complex64)
    for _ in range(10):
        for idx in torch.randperm(len(obs)).split(1024):
            loss = -net(v[idx]).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    return net.eval()


@torch.no_grad()
def evidence(movie, g, net, phase):
    i, j, h = g["i"], g["j"], g["h"]
    s = h // 2
    mid = movie.start[i] + 2 + s
    z = movie.pos[i, 2] + (s / h)[:, None] * (movie.pos[j, 0] - movie.pos[i, 2])
    a = np.rint(z).astype(int).clip(-3, 3)
    x = movie.residual.reshape(48, 11, 11)
    obs = np.stack(
        [x[mid + t, 5 + a[:, 0] + dz, 5 + a[:, 1] + dx] for t, dz, dx in RING], 1
    )
    # Under a reconnection the centre contains a weak phase-coherent echo.
    # Ring pixels include the same PSF. Temporal neighbours condition both fits.
    psf = fm.atoms(movie.psf, z - a).reshape(-1, 11, 11)
    template = np.stack([psf[:, 5 + dz, 5 + dx] * (t == 0) for t, dz, dx in RING], 1)
    c = movie.coef
    left, _ = fm.nd.forecast(c[i], s, phase["full"], "full")
    right, _ = fm.nd.forecast(c[j, ::-1], h - s, phase["full"], "full")
    pred = 0.5 * (left + right) * np.sqrt(abs(c[i, 2]) * abs(c[j, 0]))

    def score(x):
        return net(torch.as_tensor(x, dtype=torch.complex64))

    gain = score(obs - 0.35 * pred[:, None] * template) - score(obs)
    return gain.numpy().clip(-8, 8)


def data(root, code, mode="faint"):
    iq = fm.nd.iq
    field = iq.tf.split_movie(np.load(root / f"iq{iq.IDS.get(code,code)}.npy"))
    net = fit(field[:48])
    phase = {
        k: np.array(v)
        for k, v in json.loads((OUT / "gap_transfer.json").read_text())["native"][
            "weights"
        ].items()
    }
    fields, psf = fm.backgrounds((field[48:], iq.jb.hb.donors(field[:48])["psf"]))
    pool = fm.phase_pool(root, code)
    rows = []
    levels = (
        (3, 4, 6, 8, 9, 10)
        if code < 12
        else ((4, 5, 7, 8) if mode == "faint" else (4, 8))
    )
    for k in levels:
        for idx, b in enumerate(fields):
            movie, y = fm.simulate(
                b, psf, pool, k, 10200000 + 10000 * code + 100 * k + idx, mode
            )
            g = fm.graph(movie, phase)
            g.update(pos=movie.pos, coef=movie.coef, variance=movie.variance)
            g["llr"] = evidence(movie, g, net, phase)
            rows.append((g, y["next"], k))
    return rows
