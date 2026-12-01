"""Render Appendix B figure (figB1_spatial_hadamard.pdf) comparing MWPM, Corr-MWPM,
BSD+MWPM, and Tesseract under interface-only noise on the all-flag diagonal-schedule
spatial Hadamard circuits of Kishony & Fowler (arXiv:2602.09099) across d = 3, 5, 7, 9
and p in [1e-4, 1e-2], with power-law fitting lines and d_eff inset.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedFormatter, FixedLocator, LogLocator, NullFormatter
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "spatial_hadamard_all_flag.json"
OUT_PATH = ROOT / "paper" / "figB1_spatial_hadamard.pdf"

plt.rcParams.update({
    "font.family": "serif",
    "mathtext.fontset": "stix",
    "font.size": 8.2,
    "axes.titlesize": 8.8,
    "axes.labelsize": 8.2,
    "xtick.labelsize": 7.2,
    "ytick.labelsize": 7.2,
    "legend.fontsize": 6.0,
    "axes.linewidth": 0.78,
    "lines.linewidth": 1.35,
    "lines.markersize": 3.0,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

DIST_COLORS = {
    3: "#4477AA",
    5: "#228833",
    7: "#CCAA22",
    9: "#EE6677",
}


def _plot_band_curve(ax, pts, *, color, ls="-", marker="o", ms=2.7, lw=1.30, alpha_band=0.16, zorder=3, mfc=None):
    pos = sorted([t for t in pts if t[1] > 0], key=lambda x: x[0])
    if not pos:
        return
    xs = np.array([t[0] for t in pos])
    ys = np.array([t[1] for t in pos])
    lo = np.array([max(t[2], 1e-12) for t in pos])
    hi = np.array([min(t[3], 1.0) for t in pos])
    ax.plot(
        xs, ys, color=color, ls=ls, marker=marker, markersize=ms,
        markerfacecolor=color if mfc is None else mfc,
        markeredgewidth=0.65, lw=lw, zorder=zorder,
    )
    ax.fill_between(xs, lo, hi, color=color, alpha=alpha_band, linewidth=0, zorder=zorder - 1)


def _fit_power_law(pts: list[tuple[float, int, int]], n_fit: int = 3) -> tuple[float, float, float, float, float]:
    """Fit log10(P_L) = slope * log10(p) + intercept on the lowest n_fit points with >= 50 errors.
    Returns (d_eff, slope, intercept, p_min_fit, p_max_fit).
    """
    valid = sorted([(p, e, n) for p, e, n in pts if e >= 50 and n > 0], key=lambda x: x[0])
    use = valid[:n_fit] if len(valid) >= n_fit else valid
    if len(use) < 2:
        return float("nan"), float("nan"), float("nan"), float("nan"), float("nan")
    lp = np.array([np.log10(x[0]) for x in use])
    ll = np.array([np.log10(x[1] / x[2]) for x in use])
    w = np.array([np.sqrt(x[1] / max(1.0 - x[1] / x[2], 1e-12)) for x in use])
    slope, intercept = np.polyfit(lp, ll, 1, w=w)
    return float(2.0 * slope - 1.0), float(slope), float(intercept), float(use[0][0]), float(use[-1][0])


def _plot_fit_line(ax, slope: float, intercept: float, p_max_fit: float, *, color: str, x_min: float, y_min: float, y_max: float):
    if not np.isfinite(slope):
        return
    # Extend fit line across the fitted low-p regime down to x_min (or y_min boundary)
    p_lo = x_min
    if slope > 0:
        p_at_ymin = 10.0 ** ((np.log10(y_min) - intercept) / slope)
        p_lo = max(x_min, p_at_ymin)
    p_hi = min(p_max_fit, 10.0 ** ((np.log10(y_max) - intercept) / slope) if slope > 0 else p_max_fit)
    if p_lo >= p_hi:
        return
    xs = np.logspace(np.log10(p_lo), np.log10(p_hi), 60)
    ys = 10.0 ** (slope * np.log10(xs) + intercept)
    ax.plot(xs, ys, color=color, ls=":", lw=0.95, alpha=0.42, zorder=1.5)


def main() -> None:
    data = json.loads(DATA_PATH.read_text())
    paired = data["paired_accuracy"]
    tess_iface = data["paper_tesseract_iface"]

    fig, ax = plt.subplots(figsize=(3.42, 2.88))

    dec_styles = [
        ("mwpm", "MWPM", ":", "o", "white", 1.10, 2.5),
        ("corr_mwpm", "Corr-MWPM", "--", "^", "white", 1.18, 2.7),
        ("bsd_mwpm", "BSD+MWPM", "-", "s", None, 1.42, 2.8),
        ("tesseract", "Tesseract", "-.", "D", "white", 1.10, 2.4),
    ]

    x_lim = (8.2e-5, 1.50e-2)
    y_lim = (2.0e-8, 0.25)

    deff_by_dec = {k: [] for k, *_ in dec_styles}

    for k in (1, 2, 3, 4):
        d = 2 * k + 1
        col = DIST_COLORS[d]
        sub = [c for c in paired if c["key"] == f"sh_y_k{k}_all" and c["mode"] == "iface"]
        for dkey, _, ls, mk, mfc, lw, ms in dec_styles[:3]:
            pts = [
                (c["p"], c[dkey]["pl"]["best"], c[dkey]["pl"]["low"], c[dkey]["pl"]["high"])
                for c in sub
                if c[dkey]["errors"] >= 10
            ]
            deff, slope, intercept, _, p_max_fit = _fit_power_law(
                [(c["p"], c[dkey]["errors"], c[dkey].get("shots", c["shots"])) for c in sub]
            )
            deff_by_dec[dkey].append((d, deff))
            _plot_fit_line(ax, slope, intercept, p_max_fit, color=col, x_min=x_lim[0], y_min=y_lim[0], y_max=y_lim[1])
            _plot_band_curve(
                ax, pts, color=col, ls=ls, marker=mk, mfc=mfc, lw=lw, ms=ms,
                zorder=4 if dkey == "bsd_mwpm" else 3,
            )

        t_sub = [
            r for r in tess_iface
            if r["k"] == k and 8e-5 <= r["p"] <= 1.2e-2
        ]
        if t_sub:
            t_pts = [(r["p"], r["pl"]["best"], r["pl"]["low"], r["pl"]["high"]) for r in t_sub]
            deff, slope, intercept, _, p_max_fit = _fit_power_law(
                [(r["p"], r["errors"], r["shots"]) for r in t_sub]
            )
            deff_by_dec["tesseract"].append((d, deff))
            _plot_fit_line(ax, slope, intercept, p_max_fit, color=col, x_min=x_lim[0], y_min=y_lim[0], y_max=y_lim[1])
            _plot_band_curve(ax, t_pts, color=col, ls="-.", marker="D", mfc="white", lw=1.10, ms=2.4, zorder=3)

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(*x_lim)
    ax.set_ylim(*y_lim)
    xt = [1e-4, 3e-4, 1e-3, 3e-3, 1e-2]
    xl = [r"$10^{-4}$", r"$3\!\times\!10^{-4}$", r"$10^{-3}$", r"$3\!\times\!10^{-3}$", r"$10^{-2}$"]
    ax.xaxis.set_major_locator(FixedLocator(xt))
    ax.xaxis.set_major_formatter(FixedFormatter(xl))
    ax.xaxis.set_minor_locator(LogLocator(base=10.0, subs=np.arange(2, 10) * 0.1, numticks=30))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.yaxis.set_major_locator(LogLocator(base=10.0, numticks=10))
    ax.yaxis.set_minor_locator(LogLocator(base=10.0, subs=np.arange(2, 10) * 0.1, numticks=100))
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.grid(True, which="major", ls="-", lw=0.45, color="#CCCCCC", alpha=0.75)
    ax.grid(True, which="minor", ls=":", lw=0.32, color="#DDDDDD", alpha=0.50)
    ax.set_xlabel(r"Physical error rate $p$")
    ax.set_ylabel(r"Logical error rate $P_L$")

    # Symmetric 4x2 legend in empty upper-left region (4 distances + 4 decoders)
    dist_handles = [
        Line2D([], [], color=DIST_COLORS[d], ls="-", marker="s", lw=1.40, ms=2.8, label=f"$d = {d}$")
        for d in (3, 5, 7, 9)
    ]
    dec_handles = [
        Line2D(
            [], [], color="#333333", ls=ls, marker=mk,
            markerfacecolor="#333333" if mfc is None else mfc,
            markeredgewidth=0.65, lw=lw, ms=ms, label=lbl,
        )
        for _, lbl, ls, mk, mfc, lw, ms in dec_styles
    ]
    ax.legend(
        handles=dist_handles + dec_handles,
        frameon=True,
        framealpha=0.94,
        edgecolor="none",
        ncol=2,
        loc="upper left",
        fontsize=5.9,
        columnspacing=0.55,
        handlelength=1.40,
        handletextpad=0.35,
        borderpad=0.25,
        labelspacing=0.20,
    )

    # Inset: effective distance d_eff vs code distance d in empty lower-right corner
    ax_in = ax.inset_axes([0.698, 0.095, 0.282, 0.270])
    ds_ref = np.array([3, 5, 7, 9])
    ax_in.plot(ds_ref, ds_ref, color="#CCCCCC", ls="--", lw=0.80, zorder=1)
    inset_dx = {"mwpm": -0.34, "corr_mwpm": -0.11, "bsd_mwpm": 0.11, "tesseract": 0.34}
    for dkey, _, ls, mk, mfc, lw, ms in dec_styles:
        pts = deff_by_dec[dkey]
        dx = inset_dx[dkey]
        # Black/charcoal connecting line in decoder linestyle
        ax_in.plot(
            [x[0] + dx for x in pts], [x[1] for x in pts],
            color="#333333", ls=ls, lw=0.90 if dkey != "bsd_mwpm" else 1.10,
            zorder=2.5 if dkey == "bsd_mwpm" else 2.0,
        )
        # Distance-colored markers in decoder marker style (matching main plot)
        for d_val, y_val in pts:
            col = DIST_COLORS[d_val]
            ax_in.plot(
                [d_val + dx], [y_val],
                color=col, ls="none", marker=mk,
                mfc=col if mfc is None else mfc,
                ms=2.45, markeredgewidth=0.70,
                zorder=4 if dkey == "bsd_mwpm" else 3,
            )
    ax_in.set_xticks([3, 5, 7, 9])
    ax_in.set_yticks([3, 5, 7, 9])
    ax_in.set_xlim(2.05, 9.95)
    ax_in.set_ylim(2.0, 10.5)
    ax_in.set_xlabel(r"$d$", fontsize=6.1, labelpad=0.3)
    ax_in.set_ylabel(r"$d_{\mathrm{eff}}$", fontsize=6.1, labelpad=0.4)
    ax_in.tick_params(labelsize=5.5, pad=1.2)
    ax_in.set_facecolor("white")
    ax_in.grid(True, lw=0.35, color="#DDDDDD")

    fig.tight_layout(pad=0.35)
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PATH, metadata={"CreationDate": None})
    plt.close(fig)
    print(f"Wrote {OUT_PATH}")
    for dkey in ("mwpm", "corr_mwpm", "bsd_mwpm", "tesseract"):
        vals = ", ".join(f"d={d}:{v:.2f}" for d, v in deff_by_dec[dkey])
        print(f"  d_eff[{dkey:10s}]: {vals}")


if __name__ == "__main__":
    main()
