"""Virtual people: true glucose (UVA/Padova) plus everything else that moves the signal."""
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

STEP_MIN = 5
DAY = 24 * 60 // STEP_MIN
CACHE = Path(".cache")


def _glucose(args):
    """Simulate one virtual patient. Returns name, plasma, tissue, carbs; one row per 5 min."""
    name, days, seed = args
    warnings.filterwarnings("ignore")
    import pandas as pd
    import simglucose
    from simglucose.patient.t1dpatient import Action, T1DPatient

    rng = np.random.default_rng(seed)
    patient = T1DPatient.withName(name, random_init_bg=True, seed=seed)
    p = patient._params
    quest = pd.read_csv(Path(simglucose.__file__).parent / "params/Quest.csv").set_index("Name").loc[name]
    basal = p.u2ss * p.BW / 6000  # U/min

    minutes = days * 24 * 60
    carbs, bolus = np.zeros(minutes), np.zeros(minutes)
    size = p.BW / 75
    for day in range(days):
        for hour, grams, chance in ((7.5, 45, .95), (12.5, 65, .95), (16, 20, .5), (19, 75, .97), (22, 15, .3)):
            if rng.random() > chance:
                continue
            at = int(day * 1440 + hour * 60 + rng.normal(0, 45))
            cho = grams * size * rng.lognormal(0, .3)
            if not 0 <= at < minutes - 15:
                continue
            carbs[at:at + 10] += cho / 10
            if rng.random() > .08:  # sometimes the dose is forgotten
                dose_at = int(np.clip(at + rng.normal(0, 10), 0, minutes - 1))
                bolus[dose_at] += cho * rng.lognormal(0, .25) / quest.CR
    plasma, tissue = np.zeros(minutes), np.zeros(minutes)
    drift = 1.0
    rescue = 0
    for m in range(minutes):
        plasma[m] = patient.state[3] / p.Vg
        tissue[m] = patient.state[12] / p.Vg
        if m % 60 == 0:
            drift += -.1 * (drift - 1) + rng.normal(0, .06)
        if m % 180 == 0 and m and plasma[m] > 200:
            bolus[m] += .6 * (plasma[m] - 140) / quest.CF
        if plasma[m] < 65 and m - rescue > 20:  # treat a low with sugar
            carbs[m:m + 5] += 3.5 * size
            rescue = m
        patient.step(Action(insulin=basal * max(drift, 0) + bolus[m], CHO=carbs[m]))
    take = slice(None, None, STEP_MIN)
    return name, plasma[take], tissue[take], carbs.reshape(-1, STEP_MIN).sum(1)


def glucose_traces(days=15, seed=0):
    """All 30 patients, cached. The first day is dropped as warm-up."""
    path = CACHE / f"glucose_{days}d_s{seed}.npz"
    if not path.exists():
        names = [f"{g}#{i:03d}" for g in ("adolescent", "adult", "child") for i in range(1, 11)]
        with ProcessPoolExecutor() as pool:
            rows = list(pool.map(_glucose, [(n, days, seed * 1000 + i) for i, n in enumerate(names)]))
        path.parent.mkdir(exist_ok=True)
        np.savez(path, name=[r[0] for r in rows], plasma=[r[1][DAY:] for r in rows],
                 tissue=[r[2][DAY:] for r in rows], carbs=[r[3][DAY:] for r in rows])
    return dict(np.load(path))


def ou(rng, shape, sd, hours):
    """Slow random wander with standard deviation `sd` and memory of `hours`."""
    from scipy.signal import lfilter
    a = np.exp(-STEP_MIN / 60 / hours)
    e = rng.normal(0, sd * np.sqrt(1 - a * a), shape)
    e[..., 0] = rng.normal(0, sd, shape[:-1])
    return lfilter([1], [1, -a], e, axis=-1)


def _response(events, peak_min):
    """Convolve events with a rise-and-fall curve that peaks at 1 after `peak_min`."""
    from scipy.signal import lfilter
    t = np.arange(0, 6 * peak_min, STEP_MIN) / peak_min
    return lfilter(t * np.exp(1 - t), [1], events, axis=-1)


def population(skins=8, days=15, seed=0, scramble_meals=False):
    """Pair every glucose trace with `skins` different virtual skins.

    scramble_meals moves the skin's reaction to eating to random times, breaking the
    natural link between glucose and temperature / blood flow.
    """
    g = glucose_traces(days, seed)
    rng = np.random.default_rng(seed + 1)
    patients, n = g["plasma"].shape
    rep = lambda a: np.repeat(a, skins, axis=0)
    shape = (patients * skins, n)
    per = lambda mean, sd, lo, hi: np.clip(rng.normal(mean, sd, (shape[0], 1)), lo, hi)

    meals = rep(g["carbs"]) / 60.0
    shifts = rng.integers(DAY, n - DAY, shape[0])
    if scramble_meals:
        meals = np.stack([rng.permutation(np.roll(m, s)) for m, s in zip(meals, shifts)])
    meal = _response(meals, 45) * per(1, .4, 0, 2.5)
    walk = _response((rng.random(shape) < 1.5 / DAY).astype(float), 25)
    clock = np.sin(2 * np.pi * (np.arange(n) / DAY - .4))

    pressure = 1 + ou(rng, shape, .15, 2) + ou(rng, shape, .12, 12)
    temp = (per(33, .8, 30, 36) + .4 * clock + ou(rng, shape, .6, 3) + ou(rng, shape, .2, .4)
            + .4 * meal + .7 * walk)
    water = (per(.65, .03, .55, .75) + .0015 * clock + ou(rng, shape, .004, 8)
             + .002 * meal + .002 * walk - .008 * (pressure - 1))
    scatter = per(10, 1.5, 6, 15) * np.exp(ou(rng, shape, .01, 6) + .01 * (pressure - 1))
    return dict(
        patient=np.repeat(np.arange(patients), skins),
        plasma=rep(g["plasma"]), tissue=rep(g["tissue"]),
        temp=temp, pressure=pressure, water=water, scatter=scatter,
        fat=np.broadcast_to(per(.03, .015, .005, .08), shape),
        baseline=ou(rng, shape, .01, 2) + .02 * (pressure - 1),
        glucose_fraction=np.broadcast_to(per(.45, .05, .3, .6), shape),
    )
