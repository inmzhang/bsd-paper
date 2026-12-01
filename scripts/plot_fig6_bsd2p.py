"""Render Figure 6 from the paired BSD and BSD-2P color-code measurements."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedFormatter, FixedLocator, LogLocator, NullFormatter
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
plt.rcParams.update({
    "font.family": "serif",
    "mathtext.fontset": "stix",
    "font.size": 8.2,
    "axes.titlesize": 8.8,
    "axes.labelsize": 8.2,
    "xtick.labelsize": 7.3,
    "ytick.labelsize": 7.3,
    "legend.fontsize": 6.2,
    "axes.linewidth": 0.78,
    "lines.linewidth": 1.38,
    "lines.markersize": 3.4,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

DIST_COLORS = {5: "#228833", 7: "#CCAA22", 9: "#EE6677", 11: "#AA3377"}


def _plot_curve(ax, pts, *, color, ls="-", marker="o", label=None, ms=2.9, alpha_band=0.16, zorder=3, lw=1.35):
    pos = sorted([t for t in pts if t[1] > 0], key=lambda x: x[0])
    if not pos:
        return
    xs = np.array([t[0] for t in pos])
    ys = np.array([t[1] for t in pos])
    lo = np.array([max(t[2], 1e-12) for t in pos])
    hi = np.array([min(t[3], 1.0) for t in pos])
    ax.plot(xs, ys, color=color, ls=ls, marker=marker, markersize=ms, label=label, zorder=zorder, lw=lw)
    ax.fill_between(xs, lo, hi, color=color, alpha=alpha_band, linewidth=0, zorder=zorder - 1)


def render_figure(bsd2p_data: dict, main_data: dict, out_path: Path) -> None:
    """Render single-column Appendix A Figure (`paper/figA1_bsd2p.pdf`): per-round LER on 2D color codes."""
    cells = bsd2p_data["cells"]
    main_acc = main_data["accuracy"]
    dists = [5, 7, 9, 11]

    fig, ax = plt.subplots(figsize=(3.35, 2.55))
    for d in dists:
        col = DIST_COLORS[d]
        pts_bsd = [
            (c["p"], c["rates"]["bsd"]["eps_l"]["best"], c["rates"]["bsd"]["eps_l"]["low"], c["rates"]["bsd"]["eps_l"]["high"])
            for c in cells.values()
            if c["d"] == d and c["errors"]["bsd"] > 0
        ]
        pts_2p = [
            (c["p"], c["rates"]["bsd_2p"]["eps_l"]["best"], c["rates"]["bsd_2p"]["eps_l"]["low"], c["rates"]["bsd_2p"]["eps_l"]["high"])
            for c in cells.values()
            if c["d"] == d and c["errors"]["bsd_2p"] > 0
        ]
        pts_full = [
            (r["p"], r["eps_l"]["best"], r["eps_l"]["low"], r["eps_l"]["high"])
            for r in main_acc.values()
            if r["suite"] == "color" and r["distance"] == d and r["decoder_key"] == "full_tesseract" and 0.0007 <= r["p"] <= 0.0045 and r["errors"] > 0
        ]
        _plot_curve(ax, pts_bsd, color=col, ls="--", marker="o", ms=2.8, lw=1.20, alpha_band=0.11, zorder=3)
        _plot_curve(ax, pts_2p, color=col, ls="-", marker="s", label=f"$d={d}$", ms=3.0, lw=1.45, alpha_band=0.18, zorder=4)
        _plot_curve(ax, pts_full, color=col, ls=":", marker="x", ms=3.3, lw=1.20, alpha_band=0.08, zorder=2)

    ax.plot([], [], color="#333333", ls="--", marker="o", ms=2.8, lw=1.20, label="BSD+Tess.")
    ax.plot([], [], color="#333333", ls="-", marker="s", ms=3.0, lw=1.45, label="BSD-2P+Tess.")
    ax.plot([], [], color="#333333", ls=":", marker="x", ms=3.3, lw=1.20, label="Full-Tess.")

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(6.8e-4, 5.4e-3)
    ax.set_ylim(5e-8, 5e-2)
    xt = [1e-3, 2e-3, 5e-3]
    xl = [r"$10^{-3}$", r"$2\!\times\!10^{-3}$", r"$5\!\times\!10^{-3}$"]
    ax.xaxis.set_major_locator(FixedLocator(xt))
    ax.xaxis.set_major_formatter(FixedFormatter(xl))
    ax.xaxis.set_minor_locator(LogLocator(base=10.0, subs=np.arange(2, 10) * 0.1, numticks=20))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.yaxis.set_major_locator(LogLocator(base=10.0, numticks=10))
    ax.yaxis.set_minor_locator(LogLocator(base=10.0, subs=np.arange(2, 10) * 0.1, numticks=100))
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.grid(True, which="major", ls="-", lw=0.45, color="#CCCCCC", alpha=0.75)
    ax.grid(True, which="minor", ls=":", lw=0.35, color="#DDDDDD", alpha=0.55)
    ax.set_xlabel("Physical error rate $p$")
    ax.set_ylabel("Logical error rate (per round)")
    ax.legend(frameon=True, framealpha=0.94, edgecolor="none", ncol=2, loc="lower right", fontsize=6.5, columnspacing=0.50, handlelength=1.45)

    fig.tight_layout(pad=0.35)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, metadata={"CreationDate": None})
    plt.close(fig)
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    paired = json.loads((ROOT / "data" / "bsd2p_merged.json").read_text())
    main_data = json.loads((ROOT / "data" / "merged_stats.json").read_text())
    render_figure(paired, main_data, ROOT / "paper" / "figA1_bsd2p.pdf")
