"""Learn a mixture of finite-horizon renewal laws and infer its acquisition weight."""

import numpy as np
from scipy.special import softmax


def estimate(samples):
    # Latent physical interval [B,D] and the observed renewal process inside it.
    # Learn the initial distribution and the conditional terminal frame, then
    # the risk of the next fragment as a function of the remaining lifetime.
    interval = np.zeros((48, 48))
    transition = np.full((48, 8), 0.05)
    transition[np.arange(48)[:, None] < np.arange(5, 13)[None, :]] = 0.0
    transition[:, 0] = 0.05
    transition[:, 7] = 0.0
    for g, y, k in samples:
        b, d, ids = y["birth"], y["end"], y["ids"]
        np.add.at(interval, (b, d), 1)
        for i, t in enumerate(g["start"]):
            j = y["next"][i]
            delta = 0 if j < 0 else g["start"][j] - t - 3
            transition[d[ids[i]] - t, delta] += 1
    interval /= interval.sum()
    trans = transition / transition.sum(1, keepdims=True)
    return interval, trans


def simulate(model, rng):
    joint, P = model
    b, d = divmod(rng.choice(joint.size, p=joint.ravel()), 48)
    t = b
    times = [t]
    while True:
        step = rng.choice(8, p=P[d - t])
        if step == 0:
            return b, d, np.array(times)
        t += 3 + step
        times.append(t)


def rates(model):
    # Forward recursion marginalizing unseen identities and death times.
    joint, P = model
    visits = joint.copy()
    events = np.zeros((48, 8))
    for t in range(46):
        events[t] = visits[t, t:] @ P[: 48 - t]
        for h in range(1, 8):
            if t + 3 + h < 48:
                visits[t + 3 + h, t:] += visits[t, t:] * P[: 48 - t, h]
    return visits.sum(1), events


def posterior(bank, hist, grid):
    # Conditional multinomial composite likelihood of the pooled histogram.
    # Coverage of this approximation must be checked empirically.
    rate = np.stack([rates(m)[0] for m in bank])
    intensity = np.column_stack([1 - grid, grid]) @ rate
    intensity = intensity + 0.0001
    logp = np.log(intensity / intensity.sum(1, keepdims=True))
    return softmax(hist @ logp.T, axis=-1)


def context(rows, bank, grid):
    # Consecutive groups of 64 are spatial tiles. Infer on the opposite
    # checkerboard only, excluding both density replicas of the test tile.
    groups = np.array([((i % 8) + (i // 8) % 8) % 2 for i in range(len(rows))])
    hist = np.stack([np.bincount(g["start"], minlength=48) for g, _, _ in rows])
    p = posterior(bank, np.stack([hist[groups != k].sum(0) for k in (0, 1)]), grid)
    return p, groups


def odds(bank, r):
    # Per-time projection of the renewal model. Joining two fragments replaces
    # a stop at t and a new birth at t+h with one continuation.
    birth, events = 0.0, 0.0
    for weight, model in zip([1 - r, r], bank):
        birth = birth + weight * model[0].sum(1)
        events = events + weight * rates(model)[1]
    offset = np.zeros((48, 8))
    for lag in range(1, 8):
        a = np.arange(48 - 3 - lag)
        offset[a, lag] = np.log(
            (events[a, lag] + 0.0001)
            / (events[a, 0] + 0.0001)
            / (birth[a + 3 + lag] + 0.0001)
        )
    return offset


def corrections(rows, bank):
    grid = np.linspace(0, 1, 101)
    p, groups = context(rows, bank, grid)
    ref = odds(bank, 0.5)
    estimates = p @ grid
    table = [odds(bank, r) - ref for r in estimates]
    values = [
        table[group][g["start"][g["i"]], g["h"] - 1]
        for (g, _, _), group in zip(rows, groups)
    ]
    spans = 1 + np.arange(48)[None, :] - np.arange(48)[:, None]
    life = np.array([(model[0] * spans).sum() for model in bank])
    mean = (1 - estimates) * life[0] + estimates * life[1]
    truth = np.array(
        [
            np.concatenate(
                [
                    y["end"] - y["birth"] + 1
                    for (g, y, k), grp in zip(rows, groups)
                    if grp == h
                ]
            ).mean()
            for h in (0, 1)
        ]
    )
    return values, dict(
        fraction=estimates,
        span=mean,
        observed=truth,
        error=abs(mean - truth).mean(),
        fixed_error=abs(life.mean() - truth).mean(),
    )


def native(root, code, bank):
    """Out-of-support diagnostic on unlabelled contiguous native IQ."""
    from scipy.ndimage import maximum_filter
    from . import masked_iq as iq

    raw = np.load(root / f"iq{iq.IDS.get(code,code)}.npy")
    movie = iq.tf.split_movie(raw)[48:]
    amp = abs(iq.tf.tiles(movie))
    peaks = (maximum_filter(amp, size=(1, 1, 5, 5)) == amp) & (amp > 4.0)
    close = maximum_filter(peaks, size=(1, 1, 3, 3))
    # Visible triple starts are only an observable proxy on the native movies.
    # They can overlap, whereas simulated fragment starts are separated.
    counts = (peaks[:, :-2] & close[:, 1:-1] & close[:, 2:]).sum((2, 3))
    group = (np.arange(64) // 8 + np.arange(64) % 8) % 2
    hist = np.pad(
        np.stack([counts[group == k].sum(0) for k in range(2)]), ((0, 0), (0, 2))
    )
    grid = np.linspace(0, 1, 101)
    p = posterior(bank, hist[::-1], grid)
    frac = p @ grid
    intensity = np.stack([rates(m)[0] for m in bank])

    def nll(f):
        prediction = np.column_stack([1 - f, f]) @ intensity + 0.0001
        prediction = prediction[:, :46]
        return (
            -np.sum(
                hist[:, :46] * np.log(prediction / prediction.sum(1, keepdims=True))
            )
            / hist.sum()
        )

    return dict(
        triples=int(hist.sum()),
        fraction=frac,
        nll=nll(frac),
        fixed=nll(np.full(2, 0.5)),
        uniform=np.log(46.0),
    )
