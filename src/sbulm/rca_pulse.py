"""Finite-aperture, pulsed row-column response in a paraxial scalar model.
Units are mm, microseconds, MHz and mm/s except for the lag in ms.
"""

import json
import numpy as np
from scipy.special import expit
from .retention_law import OUT
from .rca_delays import DELAYS

C = 1.54
FC = 2.03125
F = FC + np.linspace(-1, 1, 41)
PITCH = 0.5
CENTRES = (np.arange(32) - 15.5) * PITCH
DEPTH = 78.0
TIMES = (np.arange(13) - 6) * 0.020


def pulse(band=0.30):
    # Gaussian transmit and receive responses in cascade, combined 60% full
    # bandwidth at half amplitude. The passband is sampled, not extrapolated.
    one = np.exp(-0.5 * np.log(2) * ((F - FC) / (band * FC)) ** 2)
    return one * one


def line_field(u, z, frequency, sub=4):
    # Midpoint quadrature over the long direction of a 16 mm line.
    q = ((np.arange(32 * sub) + 0.5) / sub - 16) * PITCH
    tap = np.sin(0.5 * np.pi * np.clip((8 - abs(q)) / 2, 0, 1)) ** 2
    return (
        np.exp(
            -1j
            * np.pi
            * frequency[:, None]
            * (u[..., None, None] - q) ** 2
            / (C * z[..., None, None])
        )
        @ tap
    ) / tap.sum()


def field(x, y, z, orientation, wide=True, sub=4):
    # Row transmit resolves y, column receive resolves x, or vice versa.
    # Separate long-axis and short-axis integrals of the Fresnel kernel.
    if orientation not in ("R", "C"):
        raise ValueError("R or C")
    u, v = (x, y) if orientation == "R" else (y, x)
    freq = F if wide else np.full_like(F, FC)
    long = line_field(u, z, freq, sub) * line_field(v, z, freq, sub)

    def strip(q, tx):
        a = CENTRES[:, None] + (0.90 * PITCH) * ((np.arange(sub) + 0.5) / sub - 0.5)
        path = (q[..., None, None] - a) ** 2 / (2 * z[..., None, None])
        if tx:
            path -= CENTRES[:, None] ** 2 / (2 * DEPTH)
        return np.exp(
            -2j * np.pi * freq[:, None, None] * path[..., None, :, :] / C
        ).mean(-1)

    tx = strip(v, True).mean(-1)
    rx = strip(u, False)
    propagation = (
        np.exp(-4j * np.pi * F * (z[..., None] - DEPTH) / C)
        * (DEPTH / z[..., None]) ** 2
    )
    out = rx * (long * tx * propagation * pulse())[..., None]
    return out.reshape(*x.shape, -1)


def response(delay, order, vz, sep, wide=True, model="moving", sub=4):
    # Two known routing alternatives. Both have the same unordered lateral
    # locations. The elevation label stays with the source across the crossing.
    zero = np.array([0.0])
    scale = np.linalg.norm(field(zero, zero, zero + DEPTH, "R", wide, sub))
    h = []
    for j, direction in enumerate(order):
        delta = 0 if model == "frozen" else j * delay * 0.001
        t = TIMES + delta
        x = np.stack([25 * t, -25 * abs(t)])[:, :, None] * [1, -1]
        y = np.broadcast_to(np.array([1, -1]) * sep / 2, x.shape)
        z = DEPTH + vz * TIMES + delta * (vz + (5 if model == "offset" else 0))
        z = np.broadcast_to(z[None, :, None], x.shape)
        h.append(field(x, y, z, direction, wide, sub) / scale)
    return np.stack(h, 2)


def basis(h, rho, snr=5):
    # H maps four independent complex gains into both events, two sources.
    a, b = np.moveaxis(h, 2, 0)
    first = np.concatenate([a, np.zeros_like(a)], -1)
    second = np.concatenate([np.zeros_like(b), b], -1)
    return np.sqrt(snr) * np.concatenate(
        [first + rho * second, np.sqrt(1 - rho**2) * second], 2
    ).swapaxes(-1, -2)


def iq_trace(h):
    # Inverse complex baseband DFT with centred fast time.
    a = h.reshape(*h.shape[:-1], len(F), len(CENTRES))
    return np.fft.fftshift(
        np.fft.ifft(np.fft.ifftshift(a, axes=-2), axis=-2, norm="ortho"), axes=-2
    )


def scores(bases, y, rng):
    # Exact sufficient-statistic simulation with common noise for all models.
    # Draw all B*e together, with covariance B*B. This avoids materializing
    # the white-noise vectors on all 2624 frequency-channel entries per frame.
    models = len(bases)
    big = np.concatenate(list(bases), axis=-1)
    big = np.concatenate([big[0], big[1]], axis=-1)
    gram = big.conj().swapaxes(1, 2) @ big
    ev, vec = np.linalg.eigh(gram)

    def cn(size):
        return (rng.normal(size=size) + 1j * rng.normal(size=size)) / np.sqrt(2)

    noise = (vec * np.sqrt(ev.clip(min=0))[:, None, :]) @ cn(
        (len(TIMES), len(ev[0]), len(y))
    )
    gain = cn((len(TIMES), 4, len(y)))
    for label in [0, 1]:
        i = label * models * 4
        noise[:, :, y == label] += gram[:, :, i : i + 4] @ gain[:, :, y == label]
    likelihood = []
    for i in range(0, gram.shape[-1], 4):
        a = gram[:, i : i + 4, i : i + 4] + np.eye(4)
        b = noise[:, i : i + 4]
        val = (b.conj() * (np.linalg.inv(a) @ b)).real.sum((0, 1)) - np.linalg.slogdet(
            a
        )[1].sum()
        likelihood.append(val)
    l0, l1 = np.split(np.array(likelihood), 2)
    return expit(l1 - l0)


def run():
    rng = np.random.default_rng(134)
    y = np.tile([0, 1], 128)
    names = ["moving", "frozen", "offset", "narrow", "coherent", "pulse_error"]
    results = []
    for us in DELAYS:
        delay = us / 1000
        for order in ["RC", "CR"]:
            for vz in [0, 15, 40]:
                for sep in [1.2, 2.4]:
                    h = response(delay, order, vz, sep)
                    freeze = response(delay, order, vz, sep, model="frozen")
                    offset = response(delay, order, vz, sep, model="offset")
                    narrow = response(delay, order, vz, sep, wide=False)
                    distorted = (
                        h.reshape(*h.shape[:-1], len(F), 32)
                        * (pulse(0.22) / pulse())[:, None]
                    ).reshape(h.shape)
                    for tau in [1.0, 8.0]:
                        rho = np.exp(-delay / tau)
                        bases = [basis(b, rho) for b in [h, freeze, offset, narrow]] + [
                            basis(h, 1),
                            basis(distorted, rho),
                        ]
                        probs = scores(bases, y, rng)
                        row = dict(delay=delay, order=order, vz=vz, sep=sep, tau=tau)
                        for name, z in zip(names, probs):
                            row[name] = dict(
                                brier=float(np.mean((z - y) ** 2)),
                                accuracy=float(np.mean((z > 0.5) == y)),
                            )
                        results.append(row)
        print(delay, len(results), flush=True)
    trace = iq_trace(response(1, "RC", 40, 2.4)[0, :, 1, 0])
    ref = response(1, "RC", 40, 2.4, sub=8)
    err = np.linalg.norm(ref - response(1, "RC", 40, 2.4)) / np.linalg.norm(ref)
    (OUT / "rca_pulse.json").write_text(
        json.dumps(
            dict(
                rows=results,
                n=len(y),
                relative_error=err,
                trace_real=trace.real.tolist(),
                trace_imag=trace.imag.tolist(),
            )
        )
        + "\n"
    )


if __name__ == "__main__":
    run()
