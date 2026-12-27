# sugar

An open project to find out whether a multi-sensor, noninvasive glucose monitor is feasible.
It starts with a digital test bench; the device will live in the same repo and share its data format.

> **Research only.** This is not a medical device. All results come from a simulator. Never use
> anything here to make treatment decisions.

## Layout

| Path | What it is |
|---|---|
| `simulator/sugar/` | Virtual patients, skin, sensor, and glucose estimators |
| `protocol/sample.h` | Data format shared by the simulator and future firmware |
| `device/` | Reserved for firmware and hardware |
| `results/` | Raw scores and charts |

## Run it

    uv sync
    uv run pytest
    uv run python -m sugar.experiment --noise 1 5 --wavelengths 8   # about 15 s each on an RTX 4080
    uv run python -m sugar.plot

The first run also simulates the patients, which takes a few minutes and is then cached. Add
`--wandb` (after `uv sync --extra track`) to log training to Weights & Biases. It runs without a
GPU, but slowly.

## How it works

1. **Body:** 30 virtual type 1 patients from the UVA/Padova model (`simglucose`), 14 days each,
   each paired with 8 virtual skins. Skin temperature, water, scattering, contact pressure
   and blood flow all wander, and some react to meals just as glucose does.
2. **Sensor:** near-infrared absorbance at 4, 8 or 16 wavelengths, plus a skin temperature probe and
   a pressure sensor. Every channel has random noise, daily drift and an unknown offset.
3. **Estimators:** the main one is **Sugar**, a small recurrent network (`simulator/sugar/neural.py`). It is
   tested on raw readings alone ("Neural") and with the physics filter's output added ("Combined"),
   against simpler methods. Each gets one fingerstick a day and predicts glucose for the next 24 hours.
   Time of day and meals are withheld, so they cannot be used as a shortcut.
4. **Scoring:** always on patients never seen in training (5-fold).

## Results

![Sensor noise versus error](results/noise_vs_error.png)

Average error (MARD, lower is better), 8 wavelengths:

| Noise (micro-AU) | No sensor | Fourier | Linear | Physics filter | Neural | Combined |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 24.3 | 24.3 | 17.2 | 10.6 | 7.6 | **7.2** |
| 2 | 24.3 | 24.3 | 17.6 | 11.9 | 10.1 | **9.5** |
| 5 | 24.3 | 24.3 | 19.6 | 16.2 | 14.9 | **14.3** |
| 10 | 24.3 | 24.3 | 21.8 | 20.1 | **18.5** | **18.5** |
| 30 | 24.3 | 24.3 | 23.6 | 24.3 | **22.6** | 22.8 |

- **Reaching 15% error takes about 5 micro-AU of noise** per 5-minute reading, with drift of
  about 10 micro-AU a day. That means detecting a change in light of roughly 1 part in 90,000.
- **Four wavelengths fail at any noise level.** The choice of wavelengths matters more than the
  number: this set of 8 beat 16 evenly spaced ones.
- **Low glucose is much harder.** At 5 micro-AU, error below 80 mg/dL is still about 30%.

**Checks against false success** (`results/checks.jsonl`): when the sensor is made blind to glucose, the
networks fall back to 23.6-24.1%, about the same as having no sensor. When skin reactions are moved
away from meals in the test patients, scores do not change. So the networks are reading glucose
from the simulated optics, not guessing from routine.

## Known limits, all of which flatter the results

- Fat and protein spectra are **illustrative shapes, not measured data**.
- Glucose and water-temperature spectra were read by eye from published figures.
- Optics use a closed-form approximation of uniform skin, not layered Monte Carlo. It is weakest
  near 1450 nm.
- Light sources hold their wavelength perfectly. Real ones shift with temperature.
- Every person's tissue has the same spectra, and the physics filter is told the exact optics.
- Glucose's effect on scattering is left out. So are motion artefacts, sweat and other blood chemicals.
- How much skin properties wander is a plausible assumption, not fitted to recordings.

## Sources

- Water: Kou, Labrie & Chylek (1993), via [OMLC](https://omlc.org/spectra/water/data/kou93b.txt)
- Water versus temperature: [Rottgers, McKee & Utschig (2014)](https://doi.org/10.1364/OE.22.025093)
- Glucose: [Jung & Hwang (2013)](https://arxiv.org/abs/1310.0687); water displacement from Amerov,
  Chen & Arnold (2004), as cited there
- Patients: [simglucose](https://github.com/jxx123/simglucose) (MIT)

## License

Apache 2.0. See `LICENSE`.
