"""The virtual sensor head: turns body state into the numbers firmware would report."""
import numpy as np

from .body import DAY, ou
from .optics import WAVELENGTHS, absorbance

OFFSET_AU = 0.01


def measure(pop, noise_uau, n_wavelengths=4, coupling=1.0, seed=0, drift_ratio=2.0):
    """Simulate readings.

    noise_uau    random error of one 5-minute averaged absorbance reading, in micro-AU
    drift_ratio  wander of each optical channel over a day, as a multiple of noise_uau

    Each channel also gets a fixed unknown offset (about 0.01 AU), as real LEDs and
    detectors do, so only changes since calibration carry information.
    """
    rng = np.random.default_rng(seed + 77)
    nm = WAVELENGTHS[n_wavelengths]
    clean = absorbance(nm, pop["tissue"], pop["temp"], pop["water"], pop["scatter"], pop["fat"],
                       pop["baseline"], pop["glucose_fraction"], coupling)
    sigma = noise_uau * 1e-6
    drift = np.cumsum(rng.normal(0, drift_ratio * sigma / np.sqrt(DAY), clean.shape), axis=1)
    optical = clean + rng.normal(0, sigma, clean.shape) + drift
    optical += rng.normal(0, OFFSET_AU, (clean.shape[0], 1, clean.shape[2]))
    shape = pop["temp"].shape
    return dict(
        nm=np.array(nm),
        optical=optical,
        temp=pop["temp"] + ou(rng, shape, .1, 1) + rng.normal(0, .02, shape),  # skin surface, not depth
        pressure=pop["pressure"] + rng.normal(0, .01, shape),
    )
