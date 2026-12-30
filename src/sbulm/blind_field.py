"""Conditional density of a missing complex field, without fragment input."""

import numpy as np
import torch
from torch import nn
from . import local_innovations as loc, masked_iq as iq


def design(data):
    base, x, _ = data
    # Visible innovations and nine phase-rotated spatial stencils. Complex
    # predictors rotate with the field. Scale and mixture weights are invariant.
    z = torch.as_tensor(x, dtype=torch.complex64)
    b = torch.as_tensor(base, dtype=torch.complex64)
    scale = torch.stack(
        [
            abs(b),
            abs(z[:, :20]).mean(1),
            abs(z[:, 20:]).mean(1),
            abs(z[:, 24]),
            abs(z[:, :20]).amax(1),
        ],
        1,
    ).log1p()
    return b, z, scale


class Field(nn.Module):
    def __init__(self, components=3):
        super().__init__()
        self.coef = nn.Parameter(torch.randn(29, components, 2) * 0.005)
        self.net = nn.Sequential(
            nn.Linear(5, 16), nn.SiLU(), nn.Linear(16, 2 * components)
        )

    def forward(self, b, z, scale):
        logits, lv = self.net(scale).chunk(2, 1)
        mu = b[:, None] + z @ torch.view_as_complex(self.coef)
        return logits.log_softmax(1), mu, lv.clamp(-9, 8)


def loss(params, y):
    logw, mu, lv = params
    return np.log(np.pi) - torch.logsumexp(
        logw - lv - abs(y[:, None] - mu).square() * (-lv).exp(), 1
    )


def train(data, y, components):
    torch.manual_seed(1070)
    model = Field(components)
    opt = torch.optim.AdamW(model.parameters(), lr=0.009)
    for _ in range(16):
        for idx in torch.randperm(len(y)).split(1024):
            out = model(*(a[idx] for a in data))
            objective = loss(out, y[idx]).mean()
            opt.zero_grad()
            objective.backward()
            opt.step()
    return model.eval()


def run(root, code):
    movie = iq.tf.split_movie(np.load(root / f"iq{iq.IDS.get(code,code)}.npy"))
    cov = iq.jb.covariance(movie[:48])
    obs, y = iq.split(movie, 48)
    held, z = iq.split(movie, 68)
    a = loc.context(cov, obs)
    b = loc.context(cov, held)
    near = b[2]
    w = loc.fit(a[1], y.numpy() - a[0], np.ones(len(y), bool))
    target = z.numpy()

    def measure(pred, nll):
        err = abs(pred - target) ** 2
        power = abs(target) ** 2
        return dict(
            nmse=err.sum() / power.sum(),
            peaks=err[near].sum() / power[near].sum(),
            nll=nll.mean(),
            peak_nll=nll[near].mean(),
        )

    result = {}
    for key, v in [("background", np.zeros_like(w)), ("ridge", w)]:
        var = np.mean(abs(y.numpy() - a[0] - a[1] @ v) ** 2)
        pred = b[0] + b[1] @ v
        result[key] = measure(pred, np.log(np.pi * var) + abs(target - pred) ** 2 / var)
    for name, k in [("single", 1), ("mixture", 3)]:
        model = train(design(a), y, k)
        with torch.no_grad():
            params = model(*design(b))
            pred = (params[0].exp() * params[1]).sum(1).numpy()
            result[name] = measure(pred, loss(params, z).numpy())
    return dict(scores=result, near=int(near.sum()), pixels=len(z))
