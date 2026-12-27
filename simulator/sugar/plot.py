"""Draw the headline chart from results/sweep.jsonl."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

STYLE = {  # name: (label, colour, line style)
    "calibration_only": ("Fingerstick only, no sensor", "#6b7280", "--"),
    "shared_pattern": ("Shared pattern (Fourier)", "#b45309", ":"),
    "linear": ("Linear", "#0f766e", "-"),
    "physics_filter": ("Physics filter", "#2563eb", "-"),
    "neural": ("Neural network", "#c026d3", "-"),
    "combined": ("Combined", "#111827", "-"),
}


def load(path):
    rows = [json.loads(line) for line in Path(path).read_text().splitlines()]
    return pd.DataFrame([dict(scenario=r["scenario"], wavelengths=r["wavelengths"], noise=r["noise_uau"],
                              fold=r["fold"], method=m, **s) for r in rows for m, s in r["scores"].items()])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sweep", default="results/sweep.jsonl")
    ap.add_argument("--out", default="results/noise_vs_error.png")
    a = ap.parse_args()
    d = load(a.sweep).groupby(["wavelengths", "noise", "method"]).mard.mean().reset_index()
    counts = sorted(d.wavelengths.unique())
    fig, axes = plt.subplots(1, len(counts), figsize=(4.3 * len(counts), 4.6), sharey=True, squeeze=False)
    for ax, n in zip(axes[0], counts):
        for m, (label, colour, ls) in STYLE.items():
            s = d[(d.wavelengths == n) & (d.method == m)]
            ax.plot(s.noise, s.mard, ls, color=colour, label=label, marker="o", ms=4, lw=2)
        ax.axhline(15, color="#dc2626", lw=1)
        ax.set(xscale="log", title=f"{n} wavelengths", xlabel="Sensor noise (millionths of an AU)")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(alpha=.2)
    axes[0][0].set(ylabel="Average error, MARD (%)", ylim=(0, 30))
    axes[0][0].text(1, 15.4, "15% target", color="#dc2626", fontsize=9)
    fig.legend(*axes[0][0].get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False)
    fig.tight_layout(rect=(0, .12, 1, 1))
    fig.savefig(a.out, dpi=150)


if __name__ == "__main__":
    main()
