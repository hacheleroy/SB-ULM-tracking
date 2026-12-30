"""Controlled moving IQ sources, paired disappearance mechanisms and a native forecast."""

from pathlib import Path
import sys, json
import numpy as np
from scipy.special import softmax, logsumexp
from scipy.optimize import minimize
from scipy.ndimage import maximum_filter
from .capture_model import movie
from .cover_study import TEST
from .gap_transfer import OUT, acquire

CLASSES = ["death", "faint", "dephased", "exit"]
TIME = np.arange(-3, 6)
R = 8


def render(psf, positions):
    # Translate the empirical template without periodic wraparound.
    a = np.pad(psf, 1)
    z, x = np.mgrid[-R : R + 1, -R : R + 1]
    y = z + 4 - positions[:, :, 0, None, None]
    u = x + 4 - positions[:, :, 1, None, None]
    i = np.floor(y).astype(int)
    j = np.floor(u).astype(int)
    return sum(
        w * v * a[(i + d + 1).clip(0, 10), (j + k + 1).clip(0, 10)]
        for d, w in enumerate([1 - (y - i), y - i])
        for k, v in enumerate([1 - (u - j), u - j])
    )


def counterfactuals(background, psf, rng, stress=False):
    # Common realization until enrollment. No true motion/phase sent to inference.
    n = len(background)
    theta = rng.uniform(0, 2 * np.pi, n)
    direction = np.column_stack([np.cos(theta), np.sin(theta)])
    speed = rng.uniform(0.08, 0.30, (n, 1))
    pos = direction[:, None, :] * (speed * TIME)[:, :, None]
    bias = rng.uniform(-0.25, 0.25, (n, 1, 2))
    pos += bias
    fast = rng.uniform(0.85, 1.2, (n, 1))
    far = pos.copy()
    far[:, 4:] = bias + direction[:, None, :] * (fast * TIME[4:])[:, :, None]
    ang = rng.uniform(-np.pi, np.pi, (n, 1)) + TIME * rng.uniform(-1.2, 1.2, (n, 1))
    ang += rng.normal(0, 0.18 if not stress else 0.48, ang.shape)
    phase = np.exp(1j * ang)
    amp = rng.uniform(5, 8, (n, 1)) * np.exp(rng.normal(0, 0.08, ang.shape))
    strength = rng.uniform(0.28, 0.62, (n, 1))
    weak = amp.copy()
    weak[:, 4:] *= strength
    if stress:
        # Stress: weaker sources, phase noise and spatial jitter.
        weak[:, 4:] *= 0.7
        far[:, 4:] += rng.normal(0, 0.34, far[:, 4:].shape)
        pos[:, 4:] += rng.normal(0, 0.20, pos[:, 4:].shape)
    source = render(psf, pos) * weak[:, :, None, None]
    coherent = source * phase[:, :, None, None]
    gone = coherent.copy()
    gone[:, 4:] = 0
    dephased = coherent.copy()
    dephased[:, 4:] = source[:, 4:] * np.exp(
        1j * rng.uniform(-np.pi, np.pi, (n, 5, 1, 1))
    )
    # Same attenuation on fast and slow alternatives.
    leaving = render(psf, far) * (weak * phase)[:, :, None, None]
    leaving[:, :4] = coherent[:, :4]
    return [background + signal for signal in (gone, coherent, dephased, leaving)]


def signal_features(obs):
    # The t=5 prediction target is held apart from the eight-frame input.
    if obs.shape[1:] != (8, 17, 17):
        raise ValueError("Eight observations expected")
    n = len(obs)
    # Marginalize a finite velocity bank with weights from the observed field.
    angles = np.arange(16) * np.pi / 8
    speeds = np.array([0.0, 0.22, 0.55, 0.92, 1.18])
    vel = (
        np.stack([np.cos(angles), np.sin(angles)], 1)[None] * speeds[:, None, None]
    ).reshape(-1, 2)
    delta = np.rint(vel[:, None] * np.arange(1, 5)[None, :, None]).astype(int)
    values = obs[:, np.arange(4, 8), 8 + delta[:, :, 0], 8 + delta[:, :, 1]]
    centre = obs[:, :4, 8, 8]
    unit = lambda x: x / (abs(x) + 0.1)
    step = unit(np.mean(unit(centre[:, 1:] * centre[:, :-1].conj()), 1))
    pred = unit(centre[:, -1, None]) * step[:, None] ** np.arange(1, 5)
    aligned = unit(values) * pred[:, None, :].conj()
    near = abs(obs[:, 4:, 7:10, 7:10]).max((2, 3))
    central = np.log1p(abs(obs[:, 4:, 8, 8]))
    ref = np.log1p(abs(centre))
    base = np.column_stack(
        [ref.mean(1), ref.std(1), central, np.log1p(near), np.log1p(near).std(1)]
    )
    strength = np.log1p(abs(values))
    evidence = strength.mean(2).reshape(n, len(speeds), -1)
    support = logsumexp(5 * evidence, 2) / 5
    context = np.column_stack(
        [
            support,
            support[:, -2:].max(1) - support[:, 0],
            np.max(evidence, (1, 2)),
            np.log1p(abs(obs[:, 4:])).mean((1, 2, 3)),
        ]
    )

    def phase(z):
        return np.column_stack(
            [z.mean(1).real, abs(z.mean(1)), abs((z[:, 1:] * z[:, :-1].conj()).mean(1))]
        )

    local = phase(aligned[:, 0])
    w = softmax(5 * strength.mean(2), axis=1)
    mixed = phase((w[:, :, None] * aligned).sum(1))
    coherent = abs(unit(values).mean(2))
    coherence = np.column_stack(
        [mixed, (w * coherent).sum(1), abs(aligned.mean(2)).max(1), abs(step)]
    )
    return dict(
        fixed=np.column_stack([base, local]),
        magnitude=np.column_stack([base, context]),
        motion=np.column_stack([base, context, local, coherence]),
    )


def features(x, rng):
    a = signal_features(x[:, :8])
    changed = x[:, :8] * np.exp(1j * rng.uniform(-np.pi, np.pi, (len(x), 8, 1, 1)))
    a["rotated"] = signal_features(changed)["motion"]
    return a


def simulated(tiles, psf, code, stress=False):
    rng = np.random.default_rng(11900 + code)
    bank = []
    for _ in range(6):
        idx = np.arange(64)
        t = rng.integers(3, 43, (64, 1)) + TIME
        z = tiles[idx[:, None], t, 4:21, 4:21]
        for j, x in enumerate(counterfactuals(z, psf, rng, stress)):
            bank.append((features(x, rng), np.full(len(x), j)))
    return join(bank)


def join(bank):
    return {k: np.vstack([x[k] for x, _ in bank]) for k in bank[0][0]}, np.concatenate(
        [y for _, y in bank]
    )


def native(tiles):
    # Select peaks before seeing any subsequent frames. Forecast a central
    # detection at t=5 using only samples through t=4.
    amp = abs(tiles[:, 3:-5])
    keep = (maximum_filter(amp, (1, 1, 5, 5)) == amp) & (amp >= 4.0)
    i, t, z, x = np.where(keep[:, :, 8:17, 8:17])
    t = t + 3
    data = []
    for start in range(0, len(i), 256):
        sel = slice(start, start + 256)
        b = tiles[
            i[sel, None, None, None],
            t[sel, None, None, None] + TIME[:, None, None],
            z[sel, None, None, None] + np.arange(17)[:, None],
            x[sel, None, None, None] + np.arange(17),
        ]
        y = (abs(b[:, 8, 7:10, 7:10]).max((1, 2)) >= 4).astype(int)
        data.append((signal_features(b[:, :8]), y))
    return join(data)


def fit(x, y, n, reg=3):
    m = x.mean(0)
    s = x.std(0).clip(0.03)
    a = np.column_stack([np.ones(len(x)), ((x - m) / s).clip(-6, 6)])
    hit = np.eye(n)[y]

    def fun(w):
        score = a @ w.reshape(-1, n)
        loss = logsumexp(score, 1).sum() - (score * hit).sum() + reg * w @ w
        return loss, (a.T @ (softmax(score, 1) - hit)).ravel() + 2 * reg * w

    result = minimize(
        fun,
        np.zeros(a.shape[1] * n),
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": 600},
    )
    if not result.success:
        raise RuntimeError(result.message)
    return dict(
        mean=m.tolist(), scale=s.tolist(), coef=result.x.reshape(-1, n).tolist()
    )


def infer(x, model):
    a = np.column_stack(
        [np.ones(len(x)), ((x - model["mean"]) / model["scale"]).clip(-6, 6)]
    )
    return softmax(a @ model["coef"], 1)


def assess(data, models):
    x, y = data
    out = {}
    for key, features in x.items():
        p = infer(features, models["motion" if key == "rotated" else key])
        pred = p.argmax(1)
        cm = np.bincount(y * 4 + pred, minlength=16).reshape(4, 4)
        binary = (y == 1) | (y == 2)
        out[key] = dict(
            matrix=cm.tolist(),
            accuracy=(pred == y).mean(),
            nll=-np.log(p[np.arange(len(y)), y]).mean(),
            phase=((p[binary, 2] > p[binary, 1]) == (y[binary] == 2)).mean(),
            brier=((p - np.eye(4)[y]) ** 2).sum(1).mean(),
        )
    return out


def experiment(root):
    train = []
    native_train = []
    for code in (10, 11, 12):
        tiles, psf = movie(root, code)
        train.append(simulated(tiles[:, 48:], psf, code))
        native_train.append(native(tiles[:, 48:]))
    x, y = join(train)
    models = {k: fit(x[k], y, 4) for k in ("fixed", "motion", "magnitude")}
    a, b = join(native_train)
    direct = {k: fit(a[k], b, 2) for k in models}
    rows = {}
    for code in TEST:
        tiles, psf = movie(root, code)
        data = tiles[:, 48:]
        row = {
            key: assess(simulated(data, psf, code, flag), models)
            for key, flag in [("matched", False), ("stress", True)]
        }
        f, v = native(data)
        pred = {k: infer(f[k], direct[k])[:, 1] for k in direct}
        pred["last"] = (f["fixed"][:, 9] >= np.log(5.0)).astype(float)
        row["native"] = dict(
            n=len(v),
            prevalence=v.mean(),
            brier={k: ((p - v) ** 2).mean() for k, p in pred.items()},
        )
        rows[str(code)] = row
    return dict(
        classes=CLASSES,
        model=models,
        native_model=direct,
        train_native=len(b),
        movies=rows,
    )


def main(root):
    acquire(root)
    (OUT / "moving_echo.json").write_text(
        json.dumps(experiment(root), allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
