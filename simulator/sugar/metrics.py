import numpy as np


def score(pred, true):
    err = np.abs(pred - true)
    low = true < 80
    within = np.where(true < 100, err <= 20, err <= .2 * true)
    return dict(
        mard=float(100 * (err / true).mean()),
        mard_low=float(100 * (err[low] / true[low]).mean()) if low.any() else float("nan"),
        within_20_20=float(100 * within.mean()),
        rmse=float(np.sqrt((err ** 2).mean())),
    )
