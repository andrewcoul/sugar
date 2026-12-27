import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
import torch

from sugar import body, classical, dataset, device, metrics, neural, optics, protocol

ROOT = Path(__file__).parents[2]
SKIN = dict(glucose_mgdl=140., temp=33., water=.65, scatter=10., fat=.03, baseline=0., glucose_fraction=.45)


@pytest.fixture
def pop(monkeypatch):
    """Small population with invented glucose curves, so tests skip the slow patient model."""
    t = np.arange(4 * body.DAY)
    plasma = np.stack([140 + 50 * np.sin(2 * np.pi * t / (90 + 10 * i)) for i in range(5)])
    carbs = np.zeros_like(plasma)
    carbs[:, ::100] = 50
    monkeypatch.setattr(body, "glucose_traces", lambda *a: dict(plasma=plasma, tissue=plasma, carbs=carbs))
    return body.population(skins=2)


def test_blind_sensor_carries_no_glucose():
    nm = optics.WAVELENGTHS[8]
    a = optics.absorbance(nm, **SKIN, coupling=0)
    b = optics.absorbance(nm, **{**SKIN, "glucose_mgdl": 400.}, coupling=0)
    assert np.array_equal(a, b)


def test_skin_temperature_dwarfs_glucose():
    f = lambda **k: optics.absorbance([1550], **{**SKIN, **k})[0]
    per_mM = abs(f(glucose_mgdl=158.) - f())
    per_degree = abs(f(temp=34.) - f())
    assert per_degree > 100 * per_mM > 0


def test_filter_optics_match_simulator():
    """The filter re-implements the optics in torch; the two must not drift apart."""
    nm = optics.WAVELENGTHS[8]
    filt = classical.PhysicsFilter(nm, 1.0, device="cpu")
    t = lambda v: torch.tensor(v, dtype=torch.float64)
    got = filt.optics(t(140.), t(33.), t(.65), t(np.log(10.)), t(.03), t(.45), t(0.), 0.0).numpy()
    np.testing.assert_allclose(got, optics.absorbance(nm, **SKIN), rtol=1e-12)


def test_split_never_shares_a_patient():
    patient = np.repeat(np.arange(30), 4)
    for fold in range(5):
        groups = [set(patient[m]) for m in dataset.split(patient, fold)]
        assert sum(map(len, groups)) == 30 and len(set.union(*groups)) == 30


def test_filter_is_honest_about_uncertainty(pop):
    seg = dataset.segments(pop, device.measure(pop, 1.0, 8))
    g, sd, _ = classical.PhysicsFilter(optics.WAVELENGTHS[8], 1.0, device="cpu").run(seg)
    assert np.isfinite(g).all()
    assert (np.abs(g - seg["y"]) < 3 * sd).mean() > .8


def test_network_cannot_see_the_future():
    net = neural.Sugar(4, 16).eval()
    torch.nn.init.normal_(net.out.weight)
    x = torch.randn(1, 50, 4)
    y = x.clone()
    y[:, 30:] += 5
    a, b = net(x)[0], net(y)[0]
    assert torch.allclose(a[:, :30], b[:, :30]) and not torch.allclose(a[:, 30:], b[:, 30:])


def test_score_perfect_and_offset():
    true = np.array([[100., 200.]])
    assert metrics.score(true, true)["mard"] == 0
    assert metrics.score(true * 1.1, true)["mard"] == pytest.approx(10)


def test_protocol_round_trip(pop):
    r = device.measure(pop, 10.0, 8)
    back = protocol.decode(protocol.encode(r, 0))
    np.testing.assert_allclose(back["optical"], r["optical"][0], rtol=0, atol=1e-8)
    np.testing.assert_allclose(back["temp"], r["temp"][0], atol=1e-6)


@pytest.mark.skipif(not shutil.which("cc"), reason="needs a C compiler")
def test_c_header_matches_python(tmp_path):
    fields = protocol.SAMPLE.names
    prints = "".join(f'printf("%zu\\n", offsetof(sugar_sample_t, {f}));' for f in fields)
    src = tmp_path / "t.c"
    src.write_text(f'#include <stdio.h>\n#include <stddef.h>\n#include "sample.h"\n'
                   f'int main(void){{printf("%zu\\n", sizeof(sugar_sample_t));{prints}return 0;}}')
    subprocess.run(["cc", "-Wall", "-Werror", f"-I{ROOT / 'protocol'}", src, "-o", tmp_path / "t"], check=True)
    out = [int(v) for v in subprocess.check_output([tmp_path / "t"]).split()]
    assert out == [protocol.SAMPLE.itemsize] + [protocol.SAMPLE.fields[f][1] for f in fields]
