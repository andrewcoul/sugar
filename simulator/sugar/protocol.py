"""Python side of protocol/sample.h, so firmware and simulator share one format."""
import numpy as np

VERSION = 1
MAX_CHANNELS = 16

SAMPLE = np.dtype([
    ("version", "u1"), ("channels", "u1"), ("flags", "<u2"), ("time_s", "<u4"),
    ("wavelength_nm", "<u2", MAX_CHANNELS), ("absorbance_10nau", "<i4", MAX_CHANNELS),
    ("skin_temp_uc", "<i4"), ("pressure_milli", "<i4"),
])


def encode(reading, person, step_s=300):
    """Turn one simulated person's recording into the byte stream firmware would send."""
    optical = reading["optical"][person]
    n = optical.shape[1]
    s = np.zeros(len(optical), SAMPLE)
    s["version"], s["channels"] = VERSION, n
    s["time_s"] = np.arange(len(optical)) * step_s
    s["wavelength_nm"][:, :n] = reading["nm"]
    s["absorbance_10nau"][:, :n] = np.round(optical * 1e8)
    s["skin_temp_uc"] = np.round(reading["temp"][person] * 1e6)
    s["pressure_milli"] = np.round(reading["pressure"][person] * 1e3)
    return s.tobytes()


def decode(raw):
    s = np.frombuffer(raw, SAMPLE)
    if len(s) and (s["version"] != VERSION).any():
        raise ValueError(f"expected sample version {VERSION}")
    n = int(s["channels"][0]) if len(s) else 0
    return dict(nm=s["wavelength_nm"][0, :n] if n else np.array([]), optical=s["absorbance_10nau"][:, :n] / 1e8,
                temp=s["skin_temp_uc"] / 1e6, pressure=s["pressure_milli"] / 1e3,
                time_s=s["time_s"], flags=s["flags"])
