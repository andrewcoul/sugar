"""Cut recordings into one-day segments, each starting at a fingerstick calibration."""
import numpy as np

from .body import DAY

CAL_SAMPLES = 3


def segments(pop, reading, seed=0, stick_error=.05):
    """Everything is expressed as change since calibration.

    The start time is random for each person, so time since calibration does not
    reveal time of day. Time of day and meals are deliberately not provided.
    """
    rng = np.random.default_rng(seed + 5)
    people, n = pop["plasma"].shape
    raw = np.concatenate([reading["optical"], reading["temp"][..., None], reading["pressure"][..., None]], -1)
    out = {k: [] for k in ("x", "cal_state", "cal", "y", "patient")}
    for i in range(people):
        for start in range(rng.integers(CAL_SAMPLES, DAY), n - DAY, DAY):
            ref = raw[i, start - CAL_SAMPLES:start].mean(0)
            out["x"].append(raw[i, start:start + DAY] - ref)
            out["cal_state"].append(ref)
            out["cal"].append(pop["plasma"][i, start - 1] * (1 + rng.normal(0, stick_error)))
            out["y"].append(pop["plasma"][i, start:start + DAY])
            out["patient"].append(pop["patient"][i])
    return {k: np.array(v) for k, v in out.items()}


def split(patient, fold=0):
    """Split by virtual patient, never by time. Every fifth patient is held out for test."""
    test = patient % 5 == fold
    val = patient % 5 == (fold + 1) % 5
    return ~(test | val), val, test
