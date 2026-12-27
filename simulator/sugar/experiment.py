"""Run every estimator on the same virtual data and compare them."""
import argparse
import json
import time
from pathlib import Path

import numpy as np

from . import classical, neural
from .body import population
from .dataset import segments, split
from .device import measure
from .metrics import score
from .optics import WAVELENGTHS


def run(noise_uau, n_wavelengths, scenario="normal", skins=8, fold=0, seed=0, epochs=120, log=None):
    """scenario: normal | no_glucose (sensor blind to glucose) | scrambled (meals no longer
    line up with skin changes, in the test patients only)."""
    coupling = 0.0 if scenario == "no_glucose" else 1.0
    pop = population(skins, seed=seed)
    seg = segments(pop, measure(pop, noise_uau, n_wavelengths, coupling, seed), seed)
    train, val, test = split(seg["patient"], fold)
    if scenario == "scrambled":
        alt = population(skins, seed=seed, scramble_meals=True)
        alt = segments(alt, measure(alt, noise_uau, n_wavelengths, coupling, seed), seed)
        seg = {k: np.where(test.reshape(-1, *[1] * (v.ndim - 1)), alt[k], v) for k, v in seg.items()}

    nm = WAVELENGTHS[n_wavelengths]
    base = classical.calibration_only(seg, train)
    ekf, ekf_sd, states = classical.physics_filter(seg, nm, noise_uau, val)
    extra = np.concatenate([(ekf - base)[..., None], ekf_sd[..., None], states], -1)
    preds = {
        "hold": classical.hold(seg),
        "calibration_only": base,
        "shared_pattern": classical.shared_pattern(seg, train),
        "linear": classical.linear(seg, train),
        "physics_filter": ekf,
        "neural": neural.fit(neural.features(seg, train), base, seg["y"], train, val, epochs, seed=seed, log=log)[0],
        "combined": neural.fit(neural.features(seg, train, extra), base, seg["y"], train, val, epochs, seed=seed)[0],
    }
    return {k: score(p[test], seg["y"][test]) for k, p in preds.items()}, preds, seg, test


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--noise", type=float, nargs="+", default=[1, 3, 10, 30, 100, 300])
    ap.add_argument("--wavelengths", type=int, nargs="+", default=[4, 8, 16])
    ap.add_argument("--scenario", nargs="+", default=["normal"], choices=["normal", "no_glucose", "scrambled"])
    ap.add_argument("--folds", type=int, default=1)
    ap.add_argument("--epochs", type=int, default=120)
    ap.add_argument("--out", type=Path, default=Path("results/sweep.jsonl"))
    ap.add_argument("--wandb", action="store_true", help="log network training to Weights & Biases")
    a = ap.parse_args()
    a.out.parent.mkdir(exist_ok=True)
    for sc in a.scenario:
        for n in a.wavelengths:
            for noise in a.noise:
                for fold in range(a.folds):
                    t = time.time()
                    log = None
                    if a.wandb:
                        import wandb
                        wandb.init(project="sugar", reinit=True,
                                   config=dict(scenario=sc, wavelengths=n, noise_uau=noise, fold=fold))
                        log = wandb.log
                    scores = run(noise, n, sc, fold=fold, epochs=a.epochs, log=log)[0]
                    row = dict(scenario=sc, wavelengths=n, noise_uau=noise, fold=fold, scores=scores)
                    with a.out.open("a") as f:
                        f.write(json.dumps(row) + "\n")
                    if a.wandb:
                        wandb.log({f"test/{k}/mard": v["mard"] for k, v in scores.items()})
                        wandb.finish()
                    print(f"{sc:10s} λ={n:<2d} noise={noise:<5g} fold={fold} {time.time() - t:4.0f}s  "
                          + "  ".join(f"{k}={v['mard']:.1f}" for k, v in scores.items()), flush=True)


if __name__ == "__main__":
    main()
