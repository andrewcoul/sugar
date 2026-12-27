"""Sugar: a small recurrent network that outputs glucose and how sure it is."""
import numpy as np
import torch
from torch import nn


class Sugar(nn.Module):
    """Causal: each estimate uses only readings up to that moment."""

    def __init__(self, inputs, hidden=64):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(inputs, hidden), nn.GELU(), nn.Linear(hidden, hidden), nn.GELU())
        self.rnn = nn.GRU(hidden, hidden, batch_first=True)
        self.out = nn.Linear(hidden, 2)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, x):
        h, _ = self.rnn(self.inp(x))
        mean, logvar = self.out(h).unbind(-1)
        return mean, logvar.clamp(-6, 4)


def features(seg, train, extra=None):
    """Whitened channel changes + calibration context. No time of day, no meals.

    Whitening matters: the glucose signal is thousands of times smaller than the shared
    skin signal, so without it the network never sees glucose.
    """
    x = seg["x"]
    cov = np.cov(x[train].reshape(-1, x.shape[-1]).T)
    val, vec = np.linalg.eigh(cov)
    parts = [(x @ vec) / np.sqrt(val)]
    static = np.c_[seg["cal_state"], seg["cal"]]
    parts.append(np.repeat(static[:, None], x.shape[1], 1))
    if extra is not None:
        parts.append(extra)
    f = np.concatenate(parts, -1)
    mean, sd = f[train].mean((0, 1)), f[train].std((0, 1)) + 1e-12
    return np.clip((f - mean) / sd, -8, 8).astype(np.float32)


SCALE = 40.0


def fit(feat, base, y, train, val, epochs=120, hidden=64, seed=0, log=None):
    """Learn the correction to `base`. Keeps the epoch that is best on validation patients."""
    torch.manual_seed(seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    x = torch.tensor(feat, device=dev)
    target = torch.tensor((y - base) / SCALE, dtype=torch.float32, device=dev)
    tr, va = (torch.tensor(np.flatnonzero(m), device=dev) for m in (train, val))
    net = Sugar(x.shape[-1], hidden).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=1e-2)
    steps = epochs * (len(tr) // 128 + 1)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-3, total_steps=steps)
    loss_fn = lambda m, lv, t: (.5 * (lv + (m - t) ** 2 / lv.exp())).mean()
    best, state = float("inf"), None
    for epoch in range(epochs):
        net.train()
        for idx in torch.randperm(len(tr), device=dev).split(128):
            loss = loss_fn(*net(x[tr[idx]]), target[tr[idx]])
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            sched.step()
        net.eval()
        with torch.no_grad():
            v = loss_fn(*net(x[va]), target[va]).item()
        if log:
            log({"epoch": epoch, "train_loss": loss.item(), "val_loss": v})
        if v < best:
            best, state = v, {k: p.clone() for k, p in net.state_dict().items()}
    net.load_state_dict(state)
    net.eval()
    with torch.no_grad():
        mean, lv = net(x)
    return (base + mean.cpu().numpy() * SCALE).clip(30, 450), (lv / 2).exp().cpu().numpy() * SCALE, net
