"""Absorption spectra of skin constituents, 1300-1790 nm. Natural-log units, 1/cm.

Provenance matters more than precision here, so every table says where it came from:
  water            published table (Kou 1993)
  water vs temp    read by eye off a published figure (Rottgers 2014, Fig. 5)
  glucose          read by eye off a published figure (Jung & Hwang 2013, Fig. 4)
  fat, protein     ILLUSTRATIVE shapes only, not measured data
"""
from importlib.resources import files

import numpy as np

_w = np.loadtxt(files("sugar") / "data/water_kou1993.csv", delimiter=",", skiprows=3)

# d(mu_a)/dT of water, 1/cm per C. Rottgers et al., Opt. Express 22, 25093 (2014), Fig. 5.
_T_NM = [1300, 1350, 1380, 1400, 1412, 1425, 1440, 1460, 1490, 1520, 1550, 1600, 1650, 1700, 1750, 1790]
_T_VAL = [-.0005, .008, .03, .11, .14, .10, 0, -.07, -.11, -.10, -.075, -.042, -.032, -.025, -.017, -.003]

# Glucose in water after removing water displacement, 10 g/dL (555 mM).
# Jung & Hwang, arXiv:1310.0687, Fig. 4. Below 1470 nm the solution data are unusable
# (water artefacts), so the paper's scaled pure-glucose curve is used instead.
_G_NM = [1300, 1333, 1408, 1428, 1449, 1470, 1492, 1515, 1538, 1562, 1587, 1600, 1613, 1639, 1650,
         1678, 1700, 1724, 1754, 1790]
_G_VAL = [0, 0, .05, .226, .45, .48, .41, .447, .465, .538, .46, .44, .39, .275, .25,
          .153, .21, .20, .287, .23]

WATER_MM = 55_500.0          # molarity of pure water, mM
DISPLACEMENT = 6.245         # water molecules displaced per glucose at 37 C (Amerov 2004)
MGDL_PER_MM = 18.016


def water(nm, temp_c=33.0):
    nm = np.asarray(nm, float)
    return np.interp(nm, _w[:, 0], _w[:, 1]) + water_dT(nm) * (temp_c - 22.0)


def water_dT(nm):
    return np.interp(nm, _T_NM, _T_VAL)


def glucose_per_mM(nm):
    return np.interp(nm, _G_NM, _G_VAL) / 555.0


def _bump(nm, centre, width, height):
    return height * np.exp(-0.5 * ((np.asarray(nm, float) - centre) / width) ** 2)


def fat(nm):
    """Illustrative: strong CH overtone near 1725 nm, weaker near 1400 nm."""
    return 0.5 + _bump(nm, 1725, 18, 8) + _bump(nm, 1762, 14, 6) + _bump(nm, 1400, 30, 2)


def protein(nm):
    """Illustrative: broad NH band near 1510 nm, CH bands near 1690-1740 nm."""
    return 1.0 + _bump(nm, 1510, 45, 5) + _bump(nm, 1690, 25, 4) + _bump(nm, 1740, 20, 3)
