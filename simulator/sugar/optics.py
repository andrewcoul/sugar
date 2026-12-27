"""Body state -> light absorbance. Closed-form diffuse reflectance, not Monte Carlo.

Uses the standard semi-infinite diffusion result: with k = sqrt(3 mu_a mu_s'),
attenuation = k d - ln(1 + k d) + geometry. The approximation is weakest where water
absorbs most (about 1450 nm). Replace `absorbance` with a Monte Carlo lookup later.
"""
import numpy as np

from . import spectra

SEPARATION_CM = 0.1  # source to detector

WAVELENGTHS = {
    4: (1310, 1450, 1550, 1650),  # common telecom / sensing laser diodes
    8: (1310, 1410, 1450, 1500, 1550, 1600, 1650, 1720),
    16: tuple(np.linspace(1310, 1760, 16).round().astype(int).tolist()),
}


def absorbance(nm, glucose_mgdl, temp, water, scatter, fat, baseline, glucose_fraction, coupling=1.0):
    """Return absorbance (AU, base 10) with a trailing wavelength axis.

    glucose_mgdl      tissue-fluid glucose
    temp              tissue temperature, C
    water, fat        volume fractions; the remainder is treated as protein
    scatter           reduced scattering at 1500 nm, 1/cm
    baseline          contact loss shared by every wavelength (natural log units)
    glucose_fraction  share of tissue volume glucose can reach
    coupling          1 = real physics, 0 = glucose is invisible (the null test)
    """
    nm = np.asarray(nm, float)
    g, t, w, s, f, b, frac = (np.asarray(v, float)[..., None] for v in
                              (glucose_mgdl, temp, water, scatter, fat, baseline, glucose_fraction))
    conc = coupling * frac * g / spectra.MGDL_PER_MM  # mM averaged over tissue
    mu_w = spectra.water(nm, 33.0) + spectra.water_dT(nm) * (t - 33.0)
    mu_a = ((w - conc * spectra.DISPLACEMENT / spectra.WATER_MM) * mu_w
            + conc * spectra.glucose_per_mM(nm)
            + f * spectra.fat(nm)
            + (1 - w - f) * spectra.protein(nm))
    mu_s = s * (nm / 1500.0) ** -1.2
    kd = np.sqrt(3 * mu_a * mu_s) * SEPARATION_CM
    return (kd - np.log1p(kd) + 2 * np.log(s) + b) / np.log(10)
