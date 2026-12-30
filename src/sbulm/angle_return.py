"""Native return after a one-frame miss, using actual separated azimuth transmissions."""

from pathlib import Path
import json, sys
import numpy as np
from scipy.ndimage import maximum_filter
from . import views, moving_echo as me, temporal_field as tf
from .gap_transfer import OUT


def events(central):
    # Select t=0 peaks with enough context and an immediate drop below four.
    a = abs(central)
    top = (a == maximum_filter(a, (1, 1, 5, 5))) & (a >= 4)
    near = maximum_filter(a, (1, 1, 3, 3))
    i, t, z, x = np.where(top[:, 3:43, 2:-2, 2:-2])
    t += 3
    z += 2
    x += 2
    miss = near[i, t + 1, z, x] < 4
    loc = tuple(k[miss] for k in (i, t, z, x))
    y = np.maximum.reduce([near[i, t + h, z, x] for h in range(2, 6)])[miss] >= 4
    return loc, y.astype(int), len(miss)


def extract(tiles, loc):
    i, t, z, x = loc
    # Five frames through the first miss, no post-miss observation.
    return tiles[
        i[:, None, None, None],
        t[:, None, None, None] + np.arange(-3, 2)[:, None, None],
        z[:, None, None, None] + np.arange(-1, 2)[:, None],
        x[:, None, None, None] + np.arange(-1, 2),
    ]


def context(z):
    centre = z[:, :, 1, 1]
    step = centre[:, 1:] * centre[:, :-1].conj()
    coherence = abs(step.sum(1)) / (abs(step).sum(1) + 1.0e-6)
    return np.column_stack(
        [np.log1p(abs(centre)), np.log1p(abs(z).max((2, 3))), coherence]
    )


def diversity(w):
    # Cross-view dispersion and coherence at the reference site.
    y = w[:, :, :, 1, 1]
    u = abs(y.mean(0)) / (abs(y).mean(0) + 1e-6)
    return np.column_stack([u, np.log1p(abs(y).mean(0)), np.log1p(np.std(y, axis=0))])


def examples(root, folder, code):
    data = np.load(folder / f"views{code}.npz")
    meta = json.loads(str(data["meta"]))
    tiles, _ = me.movie(root, code)
    c = tiles[:, 48:]
    loc, y, n = events(c)
    mean = context(extract(c, loc))
    side = []
    for v in data["iq"]:
        a = tf.tiles(tf.split_movie(v))
        scale = np.median(abs(a[:, :48]), axis=(1, 2, 3)).clip(1e-6)
        side.append(extract(a[:, 48:] / scale[:, None, None, None], loc))
    bank = np.stack(side)
    narrow = diversity(bank[:3])
    extra = diversity(bank[3:])
    return (
        dict(
            compound=mean,
            three=np.column_stack([mean, narrow]),
            five=np.column_stack([mean, narrow, extra]),
        ),
        y,
    ), dict(**meta, peaks=n, miss=len(y), returns=int(y.sum()))


def experiment(root, folder):
    meta = {}
    train = []
    for code in (10, 11, 12):
        ex, meta[str(code)] = examples(root, folder, code)
        train.append(ex)
    x, y = me.join(train)
    models = {k: me.fit(a, y, 2, reg=10) for k, a in x.items()}
    rows = {}
    for code in me.TEST:
        (x, y), meta[str(code)] = examples(root, folder, code)
        row = {}
        for key, name in [
            ("compound", "compound"),
            ("three", "three"),
            ("five", "five"),
            ("shuffle", "five"),
        ]:
            u = x[name].copy()
            if key == "shuffle":
                u[:, x["three"].shape[1] :] = np.random.default_rng(
                    12200 + code
                ).permutation(u[:, x["three"].shape[1] :])
            p = me.infer(u, models[name])[:, 1]
            row[key] = dict(
                n=len(y),
                brier_sum=float(np.sum((p - y) ** 2)),
                forecast_sum=float(p.sum()),
                nll_sum=float(-np.log(np.where(y, p, 1 - p).clip(1e-12)).sum()),
            )
        rows[str(code)] = row
        print(code, len(y), y.sum(), flush=True)
    return dict(metadata=meta, models=models, movies=rows)


def main(root, folder):
    views.cache(root, folder)
    (OUT / "angle_return.json").write_text(
        json.dumps(experiment(root, folder), allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
