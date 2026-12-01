"""Render the four benchmark figures from merged accuracy and runtime measurements."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.ticker import FixedFormatter, FixedLocator, LogLocator, NullFormatter
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PAPER_DIR = ROOT / "paper"

plt.rcParams.update({
    "font.family": "serif",
    "mathtext.fontset": "stix",
    "font.size": 8.2,
    "axes.titlesize": 8.8,
    "axes.labelsize": 8.2,
    "xtick.labelsize": 7.3,
    "ytick.labelsize": 7.3,
    "legend.fontsize": 6.5,
    "axes.linewidth": 0.78,
    "lines.linewidth": 1.4,
    "lines.markersize": 3.6,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

# Colorblind-safe Okabe-Ito / Tol palette
DIST_COLORS = {3: "#4477AA", 5: "#228833", 7: "#CCAA22", 9: "#EE6677", 11: "#AA3377", 13: "#332288"}
BB_COLORS = {"bb72": "#4477AA", "bb144": "#228833", "bb288": "#AA3377"}


def _style_error_axis(
    ax,
    *,
    ylim: tuple[float, float] = (1e-8, 1.0),
    xlim: tuple[float, float] = (4.8e-4, 1.05e-2),
    show_ylabel: bool = True,
):
    """Consistent log-log error-rate axis styling."""
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    xt = [1e-3, 2e-3, 5e-3, 1e-2]
    xl = [r"$10^{-3}$", r"$2\!\times\!10^{-3}$", r"$5\!\times\!10^{-3}$", r"$10^{-2}$"]
    if xlim[0] < 7e-4:
        xt.insert(0, 5e-4)
        xl.insert(0, r"$5\!\times\!10^{-4}$")
    ax.xaxis.set_major_locator(FixedLocator(xt))
    ax.xaxis.set_major_formatter(FixedFormatter(xl))
    ax.xaxis.set_minor_locator(LogLocator(base=10.0, subs=np.arange(2, 10) * 0.1, numticks=20))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.yaxis.set_major_locator(LogLocator(base=10.0, numticks=12))
    ax.yaxis.set_minor_locator(LogLocator(base=10.0, subs=np.arange(2, 10) * 0.1, numticks=100))
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.grid(True, which="major", ls="-", lw=0.45, color="#CCCCCC", alpha=0.75)
    ax.grid(True, which="minor", ls=":", lw=0.35, color="#DDDDDD", alpha=0.55)
    ax.set_xlabel("Physical error rate $p$")
    if show_ylabel:
        ax.set_ylabel("Logical error rate (per round)")


def _set_clean_p_axis(ax, ticks_milli: list[float], xlim: tuple[float, float] | None = None):
    """Set clean log-scale physical error rate axis labeled in units of 10^-3."""
    ax.set_xscale("log")
    if xlim is not None:
        ax.set_xlim(*xlim)
    ax.xaxis.set_major_locator(FixedLocator([t * 1e-3 for t in ticks_milli]))
    ax.xaxis.set_major_formatter(FixedFormatter([f"{t:g}" for t in ticks_milli]))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel(r"Physical error rate $p$ ($\times 10^{-3}$)")


def _plot_curve(ax, pts, *, color, ls="-", marker="o", label=None, ms=3.4, alpha_band=0.20, zorder=3, lw=1.4):
    """Plot measured (errors >= 1) curve with likelihood-ratio shaded band (no empty-triangle clutter)."""
    pos = sorted([t for t in pts if t[1] > 0], key=lambda x: x[0])
    if not pos:
        return
    xs = np.array([t[0] for t in pos])
    ys = np.array([t[1] for t in pos])
    lo = np.array([max(t[2], 1e-12) for t in pos])
    hi = np.array([min(t[3], 1.0) for t in pos])
    assert np.all(lo <= ys * (1.0 + 1e-9)) and np.all(hi >= ys * (1.0 - 1e-9)), (
        f"Rendered interval excludes estimate for {label}: ys={ys}, lo={lo}, hi={hi}"
    )
    ax.plot(xs, ys, color=color, ls=ls, marker=marker, markersize=ms, label=label, zorder=zorder, lw=lw)
    ax.fill_between(xs, lo, hi, color=color, alpha=alpha_band, linewidth=0, zorder=zorder - 1)


def _canonical_rt_p50_ms(rt: dict, circuit_key: str, p: float, decoder_key: str) -> float | None:
    """Return canonical median runtime (ms) at (circuit_key, p, decoder_key), preferring higher shot counts across overlapping subsuites."""
    cands = [
        r for r in rt.values()
        if r.get("circuit_key") == circuit_key
        and abs(float(r.get("p", -1.0)) - float(p)) < 1e-9
        and r.get("decoder_key") == decoder_key
        and "p50" in r.get("e2e_us", {})
    ]
    if not cands:
        return None
    best = max(
        cands,
        key=lambda r: (
            int(r.get("shots", 0)),
            r["subsuite"] in ("scale_d", "scale_bb_p2e3"),
            r["subsuite"] == "scale_bb",
        ),
    )
    return float(best["e2e_us"]["p50"]) / 1e3


def plot_fig3_surface(merged: dict, out_path: Path):
    """Fig. 2: Rotated surface codes. Panels (a) Split vs BSD+MWPM, (b) Correlated baselines, (c)/(d) Wall-clock timings."""
    items = [r for r in merged["accuracy"].values() if r["suite"] == "surface"]
    rt = merged["runtime"]
    fig = plt.figure(figsize=(7.15, 3.75))
    gs = GridSpec(2, 3, figure=fig, width_ratios=[1.05, 1.05, 1.02], wspace=0.30, hspace=0.46)

    # (a) Split MWPM vs BSD+MWPM across d=3..13
    ax = fig.add_subplot(gs[:, 0])
    for d in (3, 5, 7, 9, 11, 13):
        col = DIST_COLORS[d]
        for dec, ls, mk in (("mwpm", "--", "o"), ("bsd_mwpm", "-", "s")):
            pts = [
                (r["p"], r["eps_l"]["best"], r["eps_l"]["low"], r["eps_l"]["high"])
                for r in items
                if r["distance"] == d and r["decoder_key"] == dec and not np.isclose(r["p"], 0.0035)
            ]
            lbl = f"$d={d}$" if dec == "bsd_mwpm" else None
            _plot_curve(ax, pts, color=col, ls=ls, marker=mk, label=lbl, ms=2.8)
    ax.plot([], [], color="#333333", ls="--", marker="o", ms=2.8, label="MWPM")
    ax.plot([], [], color="#333333", ls="-", marker="s", ms=2.8, label="BSD+MWPM")
    _style_error_axis(ax, ylim=(1e-10, 1.0), xlim=(4.8e-4, 1.32e-2), show_ylabel=True)
    ax.set_title("(a) MWPM vs. BSD+MWPM", fontsize=8.0)
    ax.legend(
        frameon=True, framealpha=0.92, edgecolor="none", ncol=2, loc="lower right",
        fontsize=6.5, columnspacing=0.40, handlelength=1.25, handletextpad=0.32, borderpad=0.25, labelspacing=0.22,
    )

    # (b) Multi-distance correlated baselines: BeliefMatching, Corr-MWPM, BSD+MWPM (d = 5, 9, 13)
    ax = fig.add_subplot(gs[:, 1])
    for d in (5, 9, 13):
        col = DIST_COLORS[d]
        for dec, ls, mk in (("belief_matching", ":", "D"), ("corr_mwpm", "-.", "^"), ("bsd_mwpm", "-", "s")):
            pts = [
                (r["p"], r["eps_l"]["best"], r["eps_l"]["low"], r["eps_l"]["high"])
                for r in items
                if r["distance"] == d and r["decoder_key"] == dec and not np.isclose(r["p"], 0.0035)
            ]
            lbl = f"$d={d}$" if dec == "bsd_mwpm" else None
            _plot_curve(ax, pts, color=col, ls=ls, marker=mk, label=lbl, ms=2.8)
    ax.plot([], [], color="#333333", ls=":", marker="D", ms=2.6, label="BeliefMatching")
    ax.plot([], [], color="#333333", ls="-.", marker="^", ms=2.8, label="Corr-MWPM")
    ax.plot([], [], color="#333333", ls="-", marker="s", ms=2.8, label="BSD+MWPM")
    _style_error_axis(ax, ylim=(1e-10, 1.0), xlim=(4.8e-4, 1.32e-2), show_ylabel=False)
    ax.set_title("(b) Correlated baselines", fontsize=8.0)
    ax.legend(
        frameon=True, framealpha=0.92, edgecolor="none", ncol=2, loc="lower right",
        fontsize=6.5, columnspacing=0.35, handlelength=1.20, handletextpad=0.30, borderpad=0.25, labelspacing=0.22,
    )

    # Column 3: Timing vs distance (top) and vs error rate (bottom)
    surf_rt_specs = [
        ("mwpm", "MWPM", "#666666", "--", "o"),
        ("corr_mwpm", "Corr-MWPM", "#CCAA22", "-.", "^"),
        ("bsd_mwpm", "BSD+MWPM", "#0077BB", "-", "s"),
        ("belief_matching", "BeliefMatching", "#EE6677", ":", "D"),
    ]

    ax_c = fig.add_subplot(gs[0, 2])
    for dec, lbl, col, ls, mk in surf_rt_specs:
        pts = sorted(
            (
                r["distance"],
                _canonical_rt_p50_ms(rt, r["circuit_key"], r["p"], dec) or (r["e2e_us"]["p50"] / 1e3),
            )
            for r in rt.values()
            if r["subsuite"] == "scale_d" and r["family"] == "surface" and r["decoder_key"] == dec
        )
        if pts:
            ax_c.plot([x for x, _ in pts], [y for _, y in pts], color=col, ls=ls, marker=mk, label=lbl, ms=2.7, lw=1.25)
    ax_c.set_yscale("log")
    ax_c.set_ylim(1.0e-3, 1.0e3)
    ax_c.set_xticks([3, 5, 7, 9, 11, 13, 15, 17])
    ax_c.set_xlabel("Code distance $d$", fontsize=7.5)
    ax_c.set_ylabel("Median time (ms)", fontsize=7.5)
    ax_c.set_title(r"(c) Time vs. $d$ ($p = 2\!\times\!10^{-3}$)", fontsize=7.8)
    ax_c.grid(True, which="major", ls="-", lw=0.45, color="#CCCCCC", alpha=0.75)
    ax_c.tick_params(labelsize=6.6)
    ax_c.legend(
        frameon=True, framealpha=0.92, edgecolor="none", ncol=1, loc="upper left",
        fontsize=6.5, handlelength=1.25, handletextpad=0.32, borderpad=0.22, labelspacing=0.18,
    )

    ax_d = fig.add_subplot(gs[1, 2])
    for dec, lbl, col, ls, mk in surf_rt_specs:
        pts = sorted(
            (
                r["p"],
                _canonical_rt_p50_ms(rt, "surface_d11", r["p"], dec) or (r["e2e_us"]["p50"] / 1e3),
            )
            for r in rt.values()
            if r["subsuite"] == "scale_p_d11" and r["circuit_key"] == "surface_d11" and r["decoder_key"] == dec
        )
        if pts:
            ax_d.plot([x for x, _ in pts], [y for _, y in pts], color=col, ls=ls, marker=mk, ms=2.7, lw=1.25)
    _set_clean_p_axis(ax_d, [1, 2, 3, 4, 6])
    ax_d.set_xlabel(r"Error rate $p$ ($\times 10^{-3}$)", fontsize=7.5)
    ax_d.set_yscale("log")
    ax_d.set_ylabel("Median time (ms)", fontsize=7.5)
    ax_d.set_title("(d) Time vs. $p$ ($d = 11$)", fontsize=7.8)
    ax_d.grid(True, which="major", ls="-", lw=0.45, color="#CCCCCC", alpha=0.75)
    ax_d.tick_params(labelsize=6.6)

    fig.subplots_adjust(left=0.075, right=0.99, top=0.92, bottom=0.12)
    fig.savefig(out_path, metadata={"CreationDate": None})
    plt.close(fig)
    print(f"Wrote {out_path}")


def plot_fig4_color(merged: dict, out_path: Path):
    """Fig. 3: 2D triangular color codes. Panels (a) Chromobius, (b) Tesseract (Split/BSD/Full), (c)/(d) Wall-clock timings."""
    items = [r for r in merged["accuracy"].values() if r["suite"] == "color"]
    rt = merged["runtime"]
    fig = plt.figure(figsize=(7.15, 3.75))
    gs = GridSpec(2, 3, figure=fig, width_ratios=[1.05, 1.05, 1.02], wspace=0.30, hspace=0.46)

    # (a) Chromobius vs BSD+Chromobius across d=3..13
    ax = fig.add_subplot(gs[:, 0])
    for d in (3, 5, 7, 9, 11, 13):
        col = DIST_COLORS[d]
        for dec, ls, mk in (("chromobius", "--", "o"), ("bsd_chromobius", "-", "s")):
            pts = [
                (r["p"], r["eps_l"]["best"], r["eps_l"]["low"], r["eps_l"]["high"])
                for r in items
                if r["distance"] == d and r["decoder_key"] == dec
            ]
            lbl = f"$d={d}$" if dec == "bsd_chromobius" else None
            _plot_curve(ax, pts, color=col, ls=ls, marker=mk, label=lbl, ms=2.8)
    ax.plot([], [], color="#333333", ls="--", marker="o", ms=2.8, label="Chromobius")
    ax.plot([], [], color="#333333", ls="-", marker="s", ms=2.8, label="BSD+Chromo.")
    _style_error_axis(ax, ylim=(1e-8, 1.0), xlim=(4.8e-4, 1.05e-2), show_ylabel=True)
    ax.set_title("(a) Chromobius", fontsize=8.0)
    ax.legend(
        frameon=True, framealpha=0.92, edgecolor="none", ncol=2, loc="lower right",
        fontsize=6.5, columnspacing=0.35, handlelength=1.20, handletextpad=0.30, borderpad=0.25, labelspacing=0.22,
    )

    # (b) Split-Tesseract, BSD+Tesseract, Full-Tesseract (d = 3, 7, 11, 13; Full-Tesseract sweeps up to d = 11)
    ax = fig.add_subplot(gs[:, 1])
    for d in (3, 7, 11, 13):
        col = DIST_COLORS[d]
        for dec, ls, mk in (("split_tesseract", "--", "^"), ("bsd_tesseract", "-", "D"), ("full_tesseract", "-.", "x")):
            if dec == "full_tesseract" and d > 11:
                continue
            pts = [
                (r["p"], r["eps_l"]["best"], r["eps_l"]["low"], r["eps_l"]["high"])
                for r in items
                if r["distance"] == d and r["decoder_key"] == dec
            ]
            lbl = f"$d={d}$" if dec == "bsd_tesseract" else None
            _plot_curve(ax, pts, color=col, ls=ls, marker=mk, label=lbl, ms=2.8)
    ax.plot([], [], color="#333333", ls="--", marker="^", ms=2.8, label="Split-Tess.")
    ax.plot([], [], color="#333333", ls="-", marker="D", ms=2.7, label="BSD+Tess.")
    ax.plot([], [], color="#333333", ls="-.", marker="x", ms=3.2, label="Full-Tess.")
    _style_error_axis(ax, ylim=(1e-8, 1.0), xlim=(4.8e-4, 1.05e-2), show_ylabel=False)
    ax.set_title("(b) Tesseract", fontsize=8.0)
    ax.legend(
        frameon=True, framealpha=0.92, edgecolor="none", ncol=2, loc="lower right",
        fontsize=6.5, columnspacing=0.35, handlelength=1.20, handletextpad=0.30, borderpad=0.25, labelspacing=0.22,
    )

    # Column 3: Timing vs distance (top, through d = 17) and vs error rate (bottom)
    col_rt_specs = [
        ("chromobius", "Chromobius", "#777777", "--", "o"),
        ("bsd_chromobius", "BSD+Chromo.", "#0077BB", "-", "s"),
        ("split_tesseract", "Split-Tess.", "#66AA55", "--", "^"),
        ("bsd_tesseract", "BSD+Tess.", "#228833", "-", "D"),
        ("full_tesseract", "Full-Tess.", "#AA3377", "-.", "x"),
    ]

    ax_c = fig.add_subplot(gs[0, 2])
    for dec, lbl, col, ls, mk in col_rt_specs:
        pts = sorted(
            (
                r["distance"],
                _canonical_rt_p50_ms(rt, r["circuit_key"], r["p"], dec) or (r["e2e_us"]["p50"] / 1e3),
            )
            for r in rt.values()
            if r["subsuite"] == "scale_d" and r["family"] == "color" and r["decoder_key"] == dec
        )
        if pts:
            ax_c.plot([x for x, _ in pts], [y for _, y in pts], color=col, ls=ls, marker=mk, label=lbl, ms=2.7, lw=1.25)
    ax_c.set_yscale("log")
    ax_c.set_ylim(1.5e-5, 2e4)
    ax_c.set_xticks([3, 5, 7, 9, 11, 13, 15, 17])
    ax_c.set_xlabel("Code distance $d$", fontsize=7.5)
    ax_c.set_ylabel("Median time (ms)", fontsize=7.5)
    ax_c.set_title(r"(c) Time vs. $d$ ($p = 2\!\times\!10^{-3}$)", fontsize=7.8)
    ax_c.grid(True, which="major", ls="-", lw=0.45, color="#CCCCCC", alpha=0.75)
    ax_c.tick_params(labelsize=6.6)
    ax_c.legend(
        frameon=True, framealpha=0.92, edgecolor="none", ncol=2, loc="lower right",
        fontsize=6.5, columnspacing=0.30, handlelength=1.15, handletextpad=0.26, borderpad=0.20, labelspacing=0.18,
    )

    ax_d = fig.add_subplot(gs[1, 2])
    for dec, lbl, col, ls, mk in col_rt_specs:
        pts = sorted(
            (
                r["p"],
                _canonical_rt_p50_ms(rt, "color_d11", r["p"], dec) or (r["e2e_us"]["p50"] / 1e3),
            )
            for r in rt.values()
            if r["subsuite"] == "scale_p_d11" and r["circuit_key"] == "color_d11" and r["decoder_key"] == dec
        )
        if pts:
            ax_d.plot([x for x, _ in pts], [y for _, y in pts], color=col, ls=ls, marker=mk, ms=2.7, lw=1.25)
    _set_clean_p_axis(ax_d, [0.5, 1, 2, 4])
    ax_d.set_xlabel(r"Error rate $p$ ($\times 10^{-3}$)", fontsize=7.5)
    ax_d.set_yscale("log")
    ax_d.set_ylabel("Median time (ms)", fontsize=7.5)
    ax_d.set_title("(d) Time vs. $p$ ($d = 11$)", fontsize=7.8)
    ax_d.grid(True, which="major", ls="-", lw=0.45, color="#CCCCCC", alpha=0.75)
    ax_d.tick_params(labelsize=6.6)

    fig.subplots_adjust(left=0.075, right=0.99, top=0.92, bottom=0.12)
    fig.savefig(out_path, metadata={"CreationDate": None})
    plt.close(fig)
    print(f"Wrote {out_path}")


def plot_fig5_bb(merged: dict, out_path: Path):
    """Fig. 4: Bivariate bicycle qLDPC. Panels (a) Relay-BP (+XYZ-Relay), (b) BP+OSD+CS-10, (c)/(d) Wall-clock timings."""
    bb_items = [r for r in merged["accuracy"].values() if r["suite"] == "bb"]
    rt = merged["runtime"]
    fig = plt.figure(figsize=(7.15, 3.75))
    gs = GridSpec(2, 3, figure=fig, width_ratios=[1.05, 1.05, 1.02], wspace=0.30, hspace=0.46)

    bb_codes = (
        ("bb72", r"$\left[\!\left[72,12,6\right]\!\right]$"),
        ("bb144", r"$\left[\!\left[144,12,12\right]\!\right]$"),
        ("bb288", r"$\left[\!\left[288,12,18\right]\!\right]$"),
    )

    # (a) Split-Relay, BSD+Relay, and XYZ-Relay
    ax = fig.add_subplot(gs[:, 0])
    for ck, cname in bb_codes:
        col = BB_COLORS[ck]
        for dec, ls, mk, ms in (("split_relay", "--", "o", 2.8), ("bsd_relay", "-", "s", 2.8), ("full_relay", ":", "x", 3.2)):
            pts = [
                (r["p"], r["eps_l"]["best"], r["eps_l"]["low"], r["eps_l"]["high"])
                for r in bb_items
                if r["circuit_key"] == ck and r["decoder_key"] == dec
            ]
            lbl = cname if dec == "bsd_relay" else None
            _plot_curve(ax, pts, color=col, ls=ls, marker=mk, label=lbl, ms=ms)
    ax.plot([], [], color="#333333", ls="--", marker="o", ms=2.8, label="Split-Relay")
    ax.plot([], [], color="#333333", ls="-", marker="s", ms=2.8, label="BSD+Relay")
    ax.plot([], [], color="#333333", ls=":", marker="x", ms=3.2, label="XYZ-Relay")
    _style_error_axis(ax, ylim=(1e-10, 1.0), xlim=(4.8e-4, 1.05e-2), show_ylabel=True)
    ax.set_title("(a) Relay-BP", fontsize=8.0)
    ax.legend(
        frameon=True, framealpha=0.92, edgecolor="none", ncol=2, loc="lower right",
        fontsize=6.5, columnspacing=0.30, handlelength=1.15, handletextpad=0.26, borderpad=0.22, labelspacing=0.20,
    )

    # (b) BP+OSD+CS-10 vs BSD+BP+OSD+CS-10
    ax = fig.add_subplot(gs[:, 1])
    for ck, cname in bb_codes:
        col = BB_COLORS[ck]
        for dec, ls, mk in (("split_bposd", "--", "^"), ("bsd_bposd", "-", "D")):
            pts = [
                (r["p"], r["eps_l"]["best"], r["eps_l"]["low"], r["eps_l"]["high"])
                for r in bb_items
                if r["circuit_key"] == ck and r["decoder_key"] == dec
            ]
            lbl = cname if dec == "bsd_bposd" else None
            _plot_curve(ax, pts, color=col, ls=ls, marker=mk, label=lbl, ms=2.7)
    ax.plot([], [], color="#333333", ls="--", marker="^", ms=2.8, label="BP+OSD")
    ax.plot([], [], color="#333333", ls="-", marker="D", ms=2.7, label="BSD+BP+OSD")
    _style_error_axis(ax, ylim=(1e-10, 1.0), xlim=(4.8e-4, 1.05e-2), show_ylabel=False)
    ax.set_title("(b) BP+OSD+CS-10", fontsize=8.0)
    ax.legend(
        frameon=True, framealpha=0.92, edgecolor="none", loc="lower right",
        fontsize=6.5, handlelength=1.30, handletextpad=0.32, borderpad=0.25, labelspacing=0.22,
    )

    # Column 3: Timing vs BB code (top) and vs error rate on [[144,12,12]] (bottom)
    bb_rt_specs = [
        ("split_relay", "Split-Relay", "#666666", "--", "o"),
        ("bsd_relay", "BSD+Relay", "#0077BB", "-", "s"),
        ("split_bposd", "BP+OSD", "#CCAA22", "--", "^"),
        ("bsd_bposd", "BSD+BP+OSD", "#228833", "-", "D"),
        ("full_relay", "XYZ-Relay", "#EE6677", ":", "x"),
    ]
    ck_to_x = {"bb72": 0, "bb144": 1, "bb288": 2}

    ax_c = fig.add_subplot(gs[0, 2])
    for dec, lbl, col, ls, mk in bb_rt_specs:
        pts = sorted(
            (
                ck_to_x[r["circuit_key"]],
                _canonical_rt_p50_ms(rt, r["circuit_key"], r["p"], dec) or (r["e2e_us"]["p50"] / 1e3),
            )
            for r in rt.values()
            if r["subsuite"] == "scale_bb_p2e3" and r["circuit_key"] in ck_to_x and r["decoder_key"] == dec
        )
        if pts:
            ax_c.plot([x for x, _ in pts], [y for _, y in pts], color=col, ls=ls, marker=mk, label=lbl, ms=2.7, lw=1.25)
    ax_c.set_yscale("log")
    ax_c.set_ylim(0.5, 8e4)
    ax_c.set_xticks([0, 1, 2])
    ax_c.set_xticklabels(["BB72", "BB144", "BB288"])
    ax_c.set_xlim(-0.2, 2.2)
    ax_c.set_xlabel("Code", fontsize=7.5)
    ax_c.set_ylabel("Median time (ms)", fontsize=7.5)
    ax_c.set_title(r"(c) Time vs. code ($p = 2\!\times\!10^{-3}$)", fontsize=7.8)
    ax_c.grid(True, which="major", ls="-", lw=0.45, color="#CCCCCC", alpha=0.75)
    ax_c.tick_params(labelsize=6.6)
    ax_c.legend(
        frameon=True, framealpha=0.92, edgecolor="none", ncol=2, loc="upper left",
        fontsize=6.5, columnspacing=0.28, handlelength=1.10, handletextpad=0.24, borderpad=0.18, labelspacing=0.16,
    )

    ax_d = fig.add_subplot(gs[1, 2])
    for dec, lbl, col, ls, mk in bb_rt_specs:
        pts = sorted(
            (
                r["p"],
                _canonical_rt_p50_ms(rt, "bb144", r["p"], dec) or (r["e2e_us"]["p50"] / 1e3),
            )
            for r in rt.values()
            if r["subsuite"] == "scale_p_bb144" and r["circuit_key"] == "bb144" and r["decoder_key"] == dec
        )
        if pts:
            ax_d.plot([x for x, _ in pts], [y for _, y in pts], color=col, ls=ls, marker=mk, ms=2.7, lw=1.25)
    _set_clean_p_axis(ax_d, [1, 2, 3, 4, 5])
    ax_d.set_xlabel(r"Error rate $p$ ($\times 10^{-3}$)", fontsize=7.5)
    ax_d.set_yscale("log")
    ax_d.set_ylabel("Median time (ms)", fontsize=7.5)
    ax_d.set_title(r"(d) Time vs. $p$ ($\left[\!\left[144,12,12\right]\!\right]$)", fontsize=7.8)
    ax_d.grid(True, which="major", ls="-", lw=0.45, color="#CCCCCC", alpha=0.75)
    ax_d.tick_params(labelsize=6.6)

    fig.subplots_adjust(left=0.075, right=0.99, top=0.92, bottom=0.12)
    fig.savefig(out_path, metadata={"CreationDate": None})
    plt.close(fig)
    print(f"Wrote {out_path}")


def plot_figC1_erasure(merged: dict, out_path: Path):
    """Figure 5. Heralded Pauli erasures across Re=0.98 uniform, Re=0.50 partial, and Re=0.98 correlated (eta=10), with shared rightmost legend column."""
    acc = merged["accuracy"]
    items = [r for r in acc.values() if r["suite"] == "erasure"]
    fig = plt.figure(figsize=(7.15, 2.55))
    gs = GridSpec(1, 4, figure=fig, width_ratios=[1.0, 1.0, 1.0, 0.44], wspace=0.31)
    axes = [fig.add_subplot(gs[0, i]) for i in range(3)]
    ax_leg = fig.add_subplot(gs[0, 3])
    ax_leg.axis("off")

    panels = [
        (
            axes[0],
            "p_sweep_Re98",
            (3, 5, 7, 9),
            "split_e_mwpm",
            [2, 5, 10, 20, 50, 100],
            (2e-7, 1.0),
            r"(a) Uniform ($R_e = 0.98$)",
            True,
        ),
        (
            axes[1],
            "p_sweep_Re50",
            (3, 5, 7, 9),
            "split_e_mwpm",
            [4, 6, 10, 15, 25],
            (2.5e-6, 0.3),
            r"(b) Partial ($R_e = 0.50$)",
            False,
        ),
        (
            axes[2],
            "p_sweep_corr_Re98",
            (3, 5, 7, 9),
            "split_e_mwpm",
            [15, 25, 40, 60, 100],
            (4e-7, 0.5),
            r"(c) Correlated ($R_e = 0.98,\,\eta = 10$)",
            False,
        ),
    ]

    for ax, subsuite, dists, split_key, xticks, ylim, title, show_ylabel in panels:
        for d in dists:
            col = DIST_COLORS[d]
            for dec, ls, mk, lw, ms, zo in (
                ("blind_mwpm", "--", "o", 0.95, 2.4, 2),
                (split_key, ":", "x", 1.25, 3.1, 3),
                ("bsd_e_mwpm", "-", "s", 1.45, 2.9, 4),
            ):
                pts = [
                    (r["p"], r["eps_l"]["best"], r["eps_l"]["low"], r["eps_l"]["high"])
                    for r in items
                    if r["subsuite"] == subsuite and r["distance"] == d and r["decoder_key"] == dec
                ]
                _plot_curve(ax, pts, color=col, ls=ls, marker=mk, label=None, ms=ms, lw=lw, zorder=zo)
        _set_clean_p_axis(ax, xticks)
        ax.set_yscale("log")
        ax.set_ylim(*ylim)
        if show_ylabel:
            ax.set_ylabel("Logical error rate (per round)")
        ax.set_title(title, fontsize=8.0)
        ax.grid(True, which="major", ls="-", lw=0.45, color="#CCCCCC", alpha=0.75)

    # Shared legend in the thin rightmost column (grouped cleanly by Distance and Decoder)
    from matplotlib.lines import Line2D
    dist_handles = [
        Line2D([], [], color=DIST_COLORS[d], ls="-", marker="s", lw=1.5, ms=3.5, label=f"$d = {d}$")
        for d in (3, 5, 7, 9)
    ]
    dec_handles = [
        Line2D([], [], color="#333333", ls="--", marker="o", lw=1.0, ms=2.8, label="Blind MWPM"),
        Line2D([], [], color="#333333", ls=":", marker="x", lw=1.3, ms=3.5, label="Split-Erasure"),
        Line2D([], [], color="#333333", ls="-", marker="s", lw=1.5, ms=3.2, label="BSD-Erasure"),
    ]
    leg1 = ax_leg.legend(
        handles=dist_handles,
        title="Distance",
        title_fontsize=6.8,
        fontsize=6.5,
        loc="upper left",
        bbox_to_anchor=(-0.10, 0.96),
        frameon=True,
        framealpha=0.95,
        edgecolor="#DDDDDD",
        handlelength=1.45,
        borderpad=0.45,
        labelspacing=0.45,
    )
    ax_leg.add_artist(leg1)
    ax_leg.legend(
        handles=dec_handles,
        title="Decoder",
        title_fontsize=6.8,
        fontsize=6.5,
        loc="lower left",
        bbox_to_anchor=(-0.10, 0.06),
        frameon=True,
        framealpha=0.95,
        edgecolor="#DDDDDD",
        handlelength=1.45,
        borderpad=0.45,
        labelspacing=0.45,
    )

    fig.subplots_adjust(left=0.075, right=0.99, top=0.89, bottom=0.18)
    fig.savefig(out_path, metadata={"CreationDate": None})
    plt.close(fig)
    print(f"Wrote {out_path}")



if __name__ == "__main__":
    merged = json.loads((ROOT / "data" / "merged_stats.json").read_text())
    plot_fig3_surface(merged, PAPER_DIR / "fig3_surface.pdf")
    plot_fig4_color(merged, PAPER_DIR / "fig4_color.pdf")
    plot_fig5_bb(merged, PAPER_DIR / "fig5_bb.pdf")
    plot_figC1_erasure(merged, PAPER_DIR / "figC1_erasure.pdf")
