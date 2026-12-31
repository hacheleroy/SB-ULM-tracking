"""Screen native matrix IQ for compact returns and test on unseen channels."""

import sys, json
import numpy as np
from scipy.ndimage import maximum_filter
from .matrix_offset import focus, line
from .flow_ranges import PhantomReader
from .retention_law import OUT

STARTS = (0, 2000, 4000, 8000, 12000, 16000, 18000)
GRID = np.arange(-5, 6) * 0.6


def split(e):
    # Stratify across both dimensions so each half spans the aperture.
    rng = np.random.default_rng(128)
    train = np.zeros(len(e), bool)
    group = (e[:, 0] > 0) * 4 + np.searchsorted([-0.004, 0, 0.004], e[:, 1])
    for g in range(8):
        ids = np.flatnonzero(group == g)
        train[rng.choice(ids, len(ids) // 2, replace=False)] = True
    return train


def manifold(p, e, wl):
    # Directions near one focal station at the same slant range.
    x, y = np.meshgrid(GRID, GRID, indexing="ij")
    xy = p[:2] + 0.001 * np.c_[x.ravel(), y.ravel()]
    z = np.sqrt(p @ p - (xy**2).sum(1))
    r = np.linalg.norm(np.c_[xy, z][:, None] - e, axis=2)
    return np.exp(2j * np.pi * (np.linalg.norm(p - e, axis=1) - r) / wl)


def trajectory(power, planar=False, moving=False):
    # Four consecutive four-echo energies. At most one grid step of drift
    # per coordinate over the 16 echoes. No access to held-out elements.
    g = len(GRID)
    idx = np.indices((g, g)).reshape(2, -1).T
    base = idx if not planar else idx[idx[:, 1] == g // 2]
    velocity = (
        np.indices((3, 3)).reshape(2, -1).T - 1 if moving else np.zeros((1, 2), int)
    )
    start = np.repeat(base, len(velocity), axis=0)
    end = start + np.tile(velocity, (len(base), 1))
    valid = ((end >= 0) & (end < g)).all(1)
    xy = np.rint(
        start[valid, None]
        + (end - start)[valid, None] * np.linspace(0, 1, 4)[None, :, None]
    ).astype(int)
    ids = xy[:, :, 0] * g + xy[:, :, 1]
    scores = power[ids, np.arange(4)].sum(1)
    return ids[scores.argmax()]


def fit(u, h, train):
    z = u[train]
    amp = h[:, train].conj() @ z / train.sum()
    power = (abs(amp) ** 2).reshape(len(h), 4, 4).sum(-1)
    total = np.sum(abs(z) ** 2)
    rank = float(np.linalg.eigvalsh(z.conj().T @ z)[-1] / total)

    def estimate(ids):
        j = ids.repeat(4)
        return h[j].T * amp[j, np.arange(16)]

    fixed = trajectory(power)
    pred = estimate(fixed)
    residual = z - pred[train]
    other = np.max(
        np.sum(abs(h[:, train].conj() @ residual / train.sum()) ** 2, axis=1)
    )
    ratio = float(other / power[fixed[0]].sum())
    quality = float(1 - np.sum(abs(residual) ** 2) / total)
    errors = {}
    for key, ids in [
        ("planar", trajectory(power, True)),
        ("free", fixed),
        ("moving", trajectory(power, moving=True)),
    ]:
        w = estimate(ids)[~train]
        errors[key] = float(
            np.sum(abs(u[~train] - w) ** 2) / np.sum(abs(u[~train]) ** 2)
        )
    return dict(
        rank=rank,
        quality=quality,
        second=ratio,
        elev_mm=float(GRID[fixed[0] % len(GRID)]),
        errors=errors,
    )


def passes(r):
    return bool(
        r["gain_db"] >= 10
        and r["rank"] >= 0.8
        and r["quality"] >= 0.25
        and r["second"] <= 0.2
    )


def controls(background, points, e, wl, train, reference):
    # Add phase ramps to the time-aligned pre-bolus channels. Use the
    # same locations, background segments and motions for all conditions.
    rng = np.random.default_rng(12800)
    tests = {}
    for i, point in enumerate(points):
        h = manifold(point, e, wl)
        alpha = rng.uniform(-0.9, 0.9)
        phi = rng.uniform(-np.pi, np.pi, 2)
        y0 = rng.uniform(-1.1, 1.1)
        t = np.linspace(-0.5, 0.5, 16)

        def signal(y, slope, j):
            xy = np.tile(point[:2], (16, 1)) + 0.001 * np.c_[alpha * t, y + 0.25 * t]
            height = np.sqrt(point @ point - (xy**2).sum(1))
            r = np.linalg.norm(np.c_[xy, height][:, None] - e, axis=2)
            return np.exp(
                2j * np.pi * (np.linalg.norm(point - e, axis=1)[:, None] - r.T) / wl
                + 1j * (phi[j] + slope * np.arange(16))
            )

        first = signal(y0, 0.43, 0)
        neighbour = signal(y0 - 1.2 * np.sign(y0), 0.43, 1)
        other = signal(y0 - 2.4 * np.sign(y0), -0.57, 1)
        for name, a in [
            ("single", first),
            ("coherent_pair", first + neighbour),
            ("pair", first + other),
        ]:
            a = a / np.sqrt(np.mean(abs(a[train]) ** 2))
            for snr in (0, 6, 12):
                b = background[i, :, 16 * (i % 9) : 16 * (i % 9 + 1)]
                u = b + a * np.sqrt(np.mean(abs(b[train]) ** 2) * 10 ** (snr / 10))
                row = fit(u, h, train)
                row["gain_db"] = 10 * np.log10(
                    np.mean(abs(u[train].mean(0)) ** 2) / reference.ravel()[i]
                )
                tests.setdefault(name, {}).setdefault(snr, []).append(
                    [
                        passes(row),
                        row["rank"],
                        row["quality"],
                        row["second"],
                        abs(row["elev_mm"] - y0),
                    ]
                )
    return {
        name: {
            snr: dict(
                n=len(r),
                accepted=int(np.sum(np.array(r)[:, 0])),
                medians=np.median(r, 0).tolist(),
            )
            for snr, r in cond.items()
        }
        for name, cond in tests.items()
    }


def screen(focused, points, e, wl, train, reference=None):
    # Training channels alone select local maxima and estimate response purity.
    y = focused.reshape(2, 48, len(e), 9, 16)
    power = np.mean(abs(y[:, :, train].mean(2)) ** 2, axis=-1)
    if reference is None:
        reference = np.median(power, axis=-1, keepdims=True)
    level = 10 * np.log10(power / reference)
    maxima = level == maximum_filter(level, size=(1, 5, 3))
    found = []
    for tube, k, t in zip(*np.where(maxima)):
        i = 48 * tube + k
        r = fit(y[tube, k, :, t], manifold(points[i], e, wl), train)
        r.update(
            tube=int(tube),
            station=int(k),
            packet=int(t),
            gain_db=float(level[tube, k, t]),
        )
        r["compact"] = passes(r)
        found.append(r)
    return found, reference


def describe(rows):
    if not rows:
        return dict(n=0)
    return dict(
        n=len(rows),
        **{
            k: float(np.mean([r["errors"][k] for r in rows]))
            for k in ["planar", "free", "moving"]
        },
        improved=float(
            np.mean([r["errors"]["free"] < r["errors"]["planar"] for r in rows])
        ),
        abs_elevation=float(np.mean([abs(r["elev_mm"]) for r in rows]))
    )


def run(folder):
    import h5py, hdf5plugin

    with h5py.File(PhantomReader(folder), "r") as f:
        g = f["custom/computed_references"]
        m = g["tube_mask"][()]
        grid = g["coordinates"][()]
        points = np.vstack([line(grid[m == i].astype(float)) for i in [1, 2]])
        e = f["probe/probe_geometry"][()].astype(float)
        s = f["tracks/track_0/scan"]
        c, fc, t0, origin = [
            s[k][()].item()
            for k in (
                "sound_speed",
                "demodulation_frequency",
                "initial_times",
                "focus_distances",
            )
        ]
        gain = s["tgc_gain_curve"][()].reshape(-1)
        train = split(e)
        results = dict(train=np.where(train)[0].tolist(), events={}, summary={})
        ref = None
        for start in STARTS:
            raw = f["tracks/track_0/data/raw_data"][start : start + 144, 0].astype("f")
            iq = raw[..., 0] + 1j * raw[..., 1]
            z = focus(points, e, c, fc, t0, origin, gain, iq - iq.mean(0))
            found, ref = screen(z, points, e, c / fc, train, ref)
            if start == 2000:
                results["controls"] = controls(z, points, e, c / fc, train, ref)
            results["events"][start] = found
            results["summary"][start] = dict(
                all=describe(found),
                compact=describe([r for r in found if r["compact"]]),
            )
            print(start, results["summary"][start], flush=True)
    (OUT / "matrix_events.json").write_text(json.dumps(results) + "\n")


if __name__ == "__main__":
    run(sys.argv[1])
