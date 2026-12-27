"""Estimators that do not use a neural network."""
import numpy as np
import torch
from sklearn.linear_model import RidgeCV

from . import spectra
from .body import DAY, STEP_MIN
from .optics import SEPARATION_CM

ALPHAS = np.logspace(-6, 4, 11)


def hold(seg):
    """Repeat the last fingerstick all day."""
    return np.repeat(seg["cal"][:, None], DAY, 1)


def calibration_only(seg, train):
    """Best guess from the fingerstick and time since it, with no sensor at all.

    This is the baseline to beat. Anything that cannot beat it is not sensing.
    """
    out = np.empty_like(seg["y"])
    for t in range(DAY):  # smooth in t by pooling a window of steps
        w = slice(max(0, t - 12), t + 13)
        x, y = seg["cal"][train], seg["y"][train][:, w].mean(1)
        slope, icpt = np.polyfit(x, y, 1)
        out[:, t] = slope * seg["cal"] + icpt
    return out


def shared_pattern(seg, train, min_period_h=1.0):
    """Fourier idea: keep the slow component that all channels have in common.

    Drop everything faster than `min_period_h`, find the leading shared component of the
    channels' cross-spectral matrix in the remaining band, then scale it to glucose.
    Generous to the method: it sees the whole day at once, including the future.
    """
    x = seg["x"] / seg["x"][train].std((0, 1))
    f = np.fft.rfft(x, axis=1)
    f[:, np.fft.rfftfreq(DAY, STEP_MIN / 60) > 1 / min_period_h] = 0
    cross = np.einsum("btc,btd->bcd", f.conj(), f).real
    vec = np.linalg.eigh(cross)[1][:, :, -1]
    vec *= np.sign(vec[:, :1])
    shared = np.einsum("btc,bc->bt", np.fft.irfft(f, DAY, axis=1), vec)
    base = calibration_only(seg, train)
    beta = np.polyfit(shared[train].ravel(), (seg["y"] - base)[train].ravel(), 1)
    return base + np.polyval(beta, shared)


def linear(seg, train):
    """Ridge regression on every channel's change since calibration."""
    base = calibration_only(seg, train)
    x = seg["x"]
    mean, cov = x[train].mean((0, 1)), np.cov(x[train].reshape(-1, x.shape[-1]).T)
    val, vec = np.linalg.eigh(cov)
    z = (x - mean) @ vec / np.sqrt(val)
    rows = z[train][:, ::4].reshape(-1, z.shape[-1])
    model = RidgeCV(ALPHAS).fit(rows, (seg["y"] - base)[train][:, ::4].ravel())
    return base + model.predict(z.reshape(-1, z.shape[-1])).reshape(z.shape[:2])


class PhysicsFilter:
    """Extended Kalman filter that inverts the optics while tracking slow body changes.

    It works on changes since calibration, so each channel's unknown offset cancels
    exactly. (Estimating the offsets instead fails badly: tiny curvature errors in them
    dwarf the glucose signal.) The state is the skin at calibration plus the change since.

    It is told the simulator's own optical equations and typical rates of change, so
    treat it as an optimistic view of classical signal processing.
    """

    # skin at calibration: (typical value, sd between people)
    INITIAL = dict(glucose=(130., 40.), temp=(33., .8), water=(.65, .03),
                   log_scatter=(np.log(10.), .15), fat=(.03, .015), fraction=(.45, .05))
    # change since calibration: sd per hour
    CHANGE = dict(glucose=27., temp=.7, water=.003, log_scatter=.006, baseline=.01, probe_error=.14)

    def __init__(self, nm, noise_uau, inflate=1.0, drift_ratio=2.0, device=None):
        self.dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
        t = lambda a: torch.tensor(np.asarray(a, float), dtype=torch.float64, device=self.dev)
        nm = np.asarray(nm, float)
        self.n, self.a, self.b = len(nm), len(self.INITIAL), len(self.CHANGE)
        self.mu_w, self.dw = t(spectra.water(nm)), t(spectra.water_dT(nm))
        self.mu_g, self.mu_f, self.mu_p = t(spectra.glucose_per_mM(nm)), t(spectra.fat(nm)), t(spectra.protein(nm))
        self.shape_s = t((nm / 1500) ** -1.2)
        sigma = noise_uau * 1e-6
        start, sd0 = (np.array(v) for v in zip(*self.INITIAL.values()))
        rate = np.array(list(self.CHANGE.values())) / np.sqrt(60 / STEP_MIN)
        drift = max(drift_ratio * sigma / np.sqrt(DAY), 1e-12)
        self.start = t(start)
        self.scale = t(np.r_[sd0, rate, np.full(self.n, sigma)])
        self.q = t(np.r_[np.zeros(self.a), np.ones(self.b), np.full(self.n, drift / sigma)])
        # at calibration: averaged noise per channel, and a little movement during averaging
        self.p0 = t(np.r_[np.ones(self.a + self.b), np.full(self.n, 3 ** -.5 * inflate)])
        self.r = t(np.r_[np.full(self.n, (sigma * inflate) ** 2), .02 ** 2])

    def optics(self, g, temp, w, ls, f, frac, b, p):
        w, ls, b = w - .008 * p, ls + .01 * p, b + .02 * p
        conc = frac * g / spectra.MGDL_PER_MM
        mu_a = ((w - conc * spectra.DISPLACEMENT / spectra.WATER_MM) * (self.mu_w + self.dw * (temp - 33))
                + conc * self.mu_g + f * self.mu_f + (1 - w - f) * self.mu_p)
        kd = torch.sqrt(3 * mu_a.clamp(min=1e-3) * torch.exp(ls) * self.shape_s) * SEPARATION_CM
        return (kd - torch.log1p(kd) + 2 * ls + b) / np.log(10)

    def predict_reading(self, z, p_now, p_cal):
        """Expected change in every channel since calibration, given one state vector."""
        v = z * self.scale
        g, temp, w, ls, f, frac = v[:self.a] + self.start
        dg, dt, dw, dls, db, dprobe = v[self.a:self.a + self.b]
        now = self.optics(g + dg, temp + dt, w + dw, ls + dls, f, frac, db, p_now - 1)
        then = self.optics(g, temp, w, ls, f, frac, torch.zeros_like(db), p_cal - 1)
        return torch.cat([now - then + v[self.a + self.b:], (dt + dprobe)[None]])

    def run(self, seg):
        """Return glucose estimate, its uncertainty, and the physical states over time."""
        t = lambda a: torch.tensor(a, dtype=torch.float64, device=self.dev)
        ref, x, cal = t(seg["cal_state"]), t(seg["x"]), t(seg["cal"])
        batch, dim, ig = len(x), self.a + self.b + self.n, self.a
        eye = torch.eye(dim, dtype=torch.float64, device=self.dev)
        z = torch.zeros(batch, dim, dtype=torch.float64, device=self.dev)
        cov = torch.diag(self.p0 ** 2).repeat(batch, 1, 1)
        z[:, 0] = (cal - self.start[0]) / self.scale[0]  # the fingerstick
        cov[:, 0, 0] = (.06 * cal / self.scale[0]) ** 2
        z[:, 1] = (ref[:, self.n] - self.start[1]) / self.scale[1]  # the skin probe
        cov[:, 1, 1] = (.1 / self.scale[1]) ** 2
        # glucose drifts back towards its average: d(change) = -(start + change - mean) / tau
        keep = np.exp(-STEP_MIN / 60 / 4.5)
        trans = eye.clone()
        trans[ig, ig] = keep
        trans[ig, 0] = -(1 - keep) * self.scale[0] / self.scale[ig]
        jac = torch.func.vmap(torch.func.jacfwd(self.predict_reading))
        fwd = torch.func.vmap(self.predict_reading)
        p_cal = ref[:, self.n + 1]
        q, r = torch.diag(self.q ** 2), torch.diag(self.r)
        out, sds = [], []
        pick = eye[0] * self.scale[0] + eye[ig] * self.scale[ig]  # glucose now = start + change
        for i in range(DAY):
            z, cov = z @ trans.T, trans @ cov @ trans.T + q
            y, p = x[:, i, :self.n + 1], x[:, i, self.n + 1] + p_cal
            z0 = z
            for _ in range(2):  # iterate because the optics are nonlinear
                h = jac(z, p, p_cal)
                s = h @ cov @ h.mT + r
                gain = torch.linalg.solve(s, h @ cov).mT
                innov = y - fwd(z, p, p_cal) - (h @ (z0 - z)[..., None])[..., 0]
                z = z0 + (gain @ innov[..., None])[..., 0]
            m = eye - gain @ h
            cov = m @ cov @ m.mT + gain @ r @ gain.mT
            out.append(z)
            sds.append((pick @ cov @ pick).clamp(min=0).sqrt())
        states = torch.stack(out, 1)
        glucose = (states @ pick + self.start[0]).clamp(30, 450)
        return (glucose.cpu().numpy(), torch.stack(sds, 1).cpu().numpy(),
                states[..., :self.a + self.b].cpu().numpy())


def physics_filter(seg, nm, noise_uau, val):
    """Run the filter, choosing how far to trust the optics on validation patients."""
    best = None
    for inflate in (1.0, 3.0, 10.0):
        g, sd, states = PhysicsFilter(nm, noise_uau, inflate).run(seg)
        err = np.nanmean(np.abs(g - seg["y"])[val] / seg["y"][val])
        if np.isfinite(g).all() and (best is None or err < best[0]):
            best = err, g, sd, states
    return best[1:]
