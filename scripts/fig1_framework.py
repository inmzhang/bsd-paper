"""Generate Fig. 1: Minimal-text PRX conceptual overview of BSD (coupled sectors, pipeline, multi-bridge limit)."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon

OUT = Path(__file__).resolve().parents[1] / "paper" / "fig1_framework.pdf"

# Consistent editorial scientific palette:
# Blue = Z primary sector, Red = X witness sector, Purple = XZ bridges, Amber = correlation highlight
INK = "#1A242E"
MUTED = "#5A6B78"
RULE = "#D0D7DE"

Z_COL, Z_FILL, Z_TILE = "#245B96", "#EAF2FA", "#C4DBF2"
X_COL, X_FILL, X_TILE = "#BD3A3A", "#FCEEEE", "#F2C6C6"
B_COL, B_FILL = "#6C4694", "#F2ECFA"
HI_COL = "#D97706"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "mathtext.fontset": "stix",
    "font.size": 8.0,
    "text.color": INK,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def node(ax, xy, label, marker, size, edge, fill, *, text_color=INK, fontsize=8.4, lw=0.95):
    ax.scatter(*xy, s=size, marker=marker, facecolor=fill, edgecolor=edge,
               linewidth=lw, zorder=5)
    ax.text(*xy, label, color=text_color, ha="center", va="center",
            fontsize=fontsize, zorder=6)


def line(ax, start, end, color, width, **kwargs):
    ax.plot([start[0], end[0]], [start[1], end[1]], color=color,
            linewidth=width, solid_capstyle="round", **kwargs)


def heading(ax, x, y, letter, title):
    ax.text(x, y, f"({letter})", va="center", fontsize=9.8, fontweight="bold", color=INK)
    ax.text(x + 17, y, title, va="center", fontsize=9.8, fontweight="bold", color=INK)


def arrow(ax, start, end, color, lw=1.25):
    ax.annotate("", xy=end, xytext=start, arrowprops={
        "arrowstyle": "-|>", "color": color, "lw": lw, "mutation_scale": 8.0,
        "shrinkA": 0, "shrinkB": 0,
    }, zorder=4)


def draw_sectors(ax):
    """(a) Exploded d=3 rotated surface code: Blue Z sector (top), Red X sector (bottom), Purple XZ bridges."""
    heading(ax, 2, 10, "a", "Coupled sectors")

    def project(u, v, y):
        return 82 + 16.0 * (u - 3) - 10.2 * (v - 3), y - 3.0 * (u - 3) - 5.1 * (v - 3)

    z_tiles = [
        [(1, 3), (1, 5), (0.25, 4.65), (0.25, 3.35)],
        [(1, 1), (3, 1), (3, 3), (1, 3)],
        [(3, 3), (5, 3), (5, 5), (3, 5)],
        [(5, 1), (5.75, 1.35), (5.75, 2.65), (5, 3)],
    ]
    x_tiles = [
        [(1, 1), (3, 1), (2.65, 0.25), (1.35, 0.25)],
        [(3, 1), (5, 1), (5, 3), (3, 3)],
        [(1, 3), (3, 3), (3, 5), (1, 5)],
        [(3, 5), (5, 5), (4.65, 5.75), (3.35, 5.75)],
    ]

    def plane(y, tiles, checks, color, tint, tile_fill):
        def polygon(pts, face, stroke, lw=0.6):
            pts = [project(u, v, y) for u, v in pts]
            ax.add_patch(Polygon(pts, closed=True, facecolor=face, edgecolor=stroke, linewidth=lw, zorder=1))

        polygon([(0.1, 0.1), (5.9, 0.1), (5.9, 5.9), (0.1, 5.9)], tint, RULE, lw=0.65)
        for tile in tiles:
            polygon(tile, tile_fill, color, lw=0.55)
        sites = [project(u, v, y) for u in (1, 3, 5) for v in (1, 3, 5)]
        ax.scatter(*zip(*sites), s=7.5, facecolor="white", edgecolor=color, linewidth=0.5, zorder=2.5)
        pts = [project(u, v, y) for u, v in checks]
        ax.plot(*zip(*pts), color=color, lw=1.35, zorder=2.6)
        return pts

    z = plane(68, z_tiles, [(0.6, 4), (2, 2), (4, 4), (5.4, 2)], Z_COL, "#F4F8FD", Z_TILE)
    x = plane(178, x_tiles, [(2, 0.6), (4, 2), (2, 4), (4, 5.4)], X_COL, "#FDF6F6", X_TILE)

    b1, b2 = project(3, 3, 123), project(5, 3, 123)
    for start, end in [(b1, z[1]), (b1, x[2]), (b2, z[3])]:
        line(ax, start, end, "#9A89B0", 0.95, ls="--", zorder=2.8)
    ax.plot(*zip(z[2], b1, x[1], b2, z[2]), color=HI_COL, lw=2.15, zorder=3.5)

    for prefix, pts, col in [("z", z, Z_COL), ("x", x, X_COL)]:
        for i, xy in enumerate(pts, 1):
            node(ax, xy, f"${prefix}_{i}$", "s", 124, col, col, text_color="white", fontsize=8.3)
    for i, xy in enumerate([b1, b2], 1):
        node(ax, xy, f"$b_{i}$", "D", 142, B_COL, B_FILL, text_color=B_COL, fontsize=8.4, lw=1.05)

    # Minimal, crisp labels
    ax.text(4, 34, r"$V_Z$", color=Z_COL, va="center", fontsize=9.2, fontweight="bold")
    line(ax, (132, 34), (143, 34), Z_COL, 1.35)
    ax.text(147, 34, r"$E_Z$", color=Z_COL, va="center", fontsize=8.4)

    ax.text(4, 212, r"$V_X$", color=X_COL, va="center", fontsize=9.2, fontweight="bold")
    line(ax, (132, 212), (143, 212), X_COL, 1.35)
    ax.text(147, 212, r"$E_X$", color=X_COL, va="center", fontsize=8.4)

    ax.text(16, 123, r"$E_{XZ}$", color=B_COL, va="center", fontsize=9.2, fontweight="bold")


def draw_pipeline(ax):
    """(b) Graph-operation BSD pipeline: Witness BP on G_X -> Bridge fold -> Primary solver on (D_Z, L_Z)."""
    heading(ax, 180, 10, "b", "BSD decoding pipeline")

    def stage_frame(left, top, width, height, title, color, fill):
        patch = FancyBboxPatch(
            (left, top), width, height,
            boxstyle="round,pad=0,rounding_size=5.0",
            facecolor=fill, edgecolor=color, linewidth=1.0, zorder=1.5,
        )
        ax.add_patch(patch)
        ax.text(left + width / 2, top + 9.5, title, color=color, ha="center", va="center",
                fontsize=8.2, fontweight="bold", zorder=3)

    def pill(cx, cy, label, color, fill):
        w, h = 23, 13
        patch = FancyBboxPatch(
            (cx - w / 2, cy - h / 2), w, h,
            boxstyle="round,pad=0,rounding_size=3.8",
            facecolor=fill, edgecolor=color, linewidth=0.85, zorder=2,
        )
        ax.add_patch(patch)
        ax.text(cx, cy, label, color=color, ha="center", va="center",
                fontsize=8.3, fontweight="bold", zorder=3)

    top_y, card_h = 39, 71
    mid_y = top_y + card_h / 2

    # Stage 1: Witness BP on compressed witness Tanner graph G_X
    stage_frame(181, top_y, 88, card_h, "Witness BP", X_COL, "#FDF6F6")
    pill(225, 25, r"$s_X$", X_COL, X_FILL)
    arrow(ax, (225, 32), (225, top_y - 1.5), X_COL, lw=1.15)

    # Mini Tanner graph G_X: 3 check squares (middle active) + 2 footprint circles
    gx_c = [(198, 67), (225, 67), (252, 67)]
    gx_f = [(211, 95), (240, 95)]
    for ci, fi in [(0, 0), (1, 0), (1, 1), (2, 1)]:
        line(ax, gx_c[ci], gx_f[fi], "#D8A6A6", 1.0, zorder=2.2)
    # Active message-passing arrows along Tanner edges
    for (p1, p2, rad) in [
        ((221, 72), (213, 88), 0.28),
        ((215, 89), (223, 73), 0.28),
        ((202, 72), (209, 88), -0.22),
        ((229, 72), (237, 88), -0.22),
    ]:
        ax.add_patch(FancyArrowPatch(
            p1, p2, connectionstyle=f"arc3,rad={rad}",
            arrowstyle="-|>", mutation_scale=5.5,
            color=X_COL, lw=0.9, zorder=3.5,
        ))
    for idx, xy in enumerate(gx_c):
        fired = idx == 1
        ax.scatter(*xy, s=62, marker="s", facecolor=X_COL if fired else "white",
                   edgecolor=X_COL, linewidth=0.95, zorder=5)
    # Active footprint f highlighted + quiet footprint
    node(ax, gx_f[0], "$f$", "o", 98, X_COL, X_TILE, text_color=X_COL, fontsize=7.6, lw=1.15)
    ax.scatter(*gx_f[1], s=58, marker="o", facecolor="white", edgecolor=X_COL, linewidth=0.9, zorder=5)
    ax.text(259, 102, r"$G_X$", color=MUTED, ha="center", va="center", fontsize=7.0, zorder=3)

    # Stage 2: Bridge fold (footprint f splits against c_j -> bridge p~_j (+) E_Z)
    stage_frame(295, top_y, 88, card_h, "Bridge fold", B_COL, "#F8F5FC")

    fp_pt = (310, 81)
    cj_pt = (336, 66)
    bj_pt = (336, 94)
    ez_pt = (367, 66)
    xor_pt = (367, 94)

    # Split edges from footprint f to competing parity c_j and bridge j
    line(ax, fp_pt, cj_pt, "#C5B4D9", 0.95, ls="--", zorder=2.2)
    arrow(ax, (315.5, 84), (329.5, 91), B_COL, lw=1.1)
    # Fold edges from bridge j and pure-primary p_pure into XOR node
    arrow(ax, (343.5, 94), (359.0, 94), B_COL, lw=1.1)
    arrow(ax, (367, 74.2), (367, 86.2), Z_COL, lw=0.95)

    node(ax, fp_pt, "$f$", "o", 98, X_COL, X_TILE, text_color=X_COL, fontsize=7.6, lw=1.1)
    node(ax, cj_pt, r"$c_j$", "o", 96, MUTED, "white", text_color=MUTED, fontsize=7.0, lw=0.85)
    node(ax, bj_pt, r"$\tilde{p}_j$", "D", 122, B_COL, B_FILL, text_color=B_COL, fontsize=7.3, lw=1.1)
    node(ax, ez_pt, r"$p_{\mathrm{pure}}$", "o", 185, Z_COL, Z_FILL, text_color=Z_COL, fontsize=5.8, lw=0.85)
    node(ax, xor_pt, r"$\oplus$", "o", 112, B_COL, "white", text_color=B_COL, fontsize=8.8, lw=1.15)

    # Stage 3: Primary decoder on unchanged graph (D_Z, L_Z) with reweighted edge
    stage_frame(409, top_y, 88, card_h, "Primary decoder", Z_COL, "#F4F8FD")
    pill(453, 25, r"$s_Z$", Z_COL, Z_FILL)
    arrow(ax, (453, 32), (453, top_y - 1.5), Z_COL, lw=1.15)

    # Unchanged 4-check primary graph with one thick reweighted edge matching active s_Z defects
    gz = {
        "t": (453, 62),
        "l": (427, 81),
        "r": (479, 81),
        "b": (453, 99),
    }
    for u, v in [("t", "l"), ("t", "r"), ("b", "l"), ("b", "r")]:
        line(ax, gz[u], gz[v], "#B7CEE6", 1.0, zorder=2.2)
    # Thick reweighted edge updated in place via p_cond(u), guiding the primary match
    line(ax, gz["l"], gz["r"], B_COL, 2.3, zorder=3.0)
    ax.text(453, 73.5, r"$w(p_{\mathrm{cond}})$", color=B_COL, ha="center", va="center",
            fontsize=6.5, fontweight="bold",
            bbox={"facecolor": "#F4F8FD", "edgecolor": "none", "pad": 0.4}, zorder=3.5)

    for k, xy in gz.items():
        fired = k in ("l", "r")
        ax.scatter(*xy, s=62, marker="s", facecolor=Z_COL if fired else "white",
                   edgecolor=Z_COL, linewidth=0.95, zorder=5)
    ax.text(482, 102, r"$D_Z$", color=MUTED, ha="center", va="center", fontsize=7.0, zorder=3)

    # Inter-stage arrows + output + pre-stage bracket
    arrow(ax, (270.5, mid_y), (293.5, mid_y), MUTED, lw=1.2)
    ax.text(282, mid_y - 9, r"$C(f)$", color=X_COL, ha="center", va="center", fontsize=8.0, fontweight="bold")

    arrow(ax, (384.5, mid_y), (407.5, mid_y), MUTED, lw=1.2)
    ax.text(396, mid_y - 9, r"$p_{\mathrm{cond}}$", color=B_COL, ha="center", va="center", fontsize=8.0, fontweight="bold")

    arrow(ax, (498.5, mid_y), (510.0, mid_y), Z_COL, lw=1.25)
    ax.text(516.5, mid_y, r"$\hat{\ell}_Z$", color=Z_COL, ha="center", va="center", fontsize=9.2, fontweight="bold")

    # Subtle bracket grouping the BSD pre-stage
    ax.plot([181, 181, 383, 383], [114, 119, 119, 114], color=MUTED, lw=0.75)
    ax.text(282, 119, "BSD pre-stage", va="center", ha="center", fontsize=7.3,
            color=MUTED, bbox={"facecolor": "white", "edgecolor": "none", "pad": 2.6})


def draw_limitation(ax):
    """(c) Clean dual-graph multi-bridge limit: Within-column (left) and Between-column (right)."""
    heading(ax, 180, 141, "c", "Multi-bridge limit")

    # Left: Within-column (b1, b2 share primary check z1)
    ax.text(257, 156, "Within-column", color=MUTED, ha="center", va="center",
            fontsize=8.0, fontweight="bold")

    wpos = {
        "b1": (212, 193), "x1": (241, 173), "b2": (270, 193),
        "x2": (296, 173), "c": (318, 193),
        "z1": (241, 219),
    }
    for path in [("b1", "x1", "b2", "x2", "c"), ("b1", "z1", "b2")]:
        ax.plot(*zip(*(wpos[k] for k in path)), color=MUTED, lw=1.1, zorder=2)

    arc_w = FancyArrowPatch(
        (221, 193), (261, 193),
        arrowstyle="<->", mutation_scale=6.2,
        color=HI_COL, lw=1.15, ls="--", zorder=3,
    )
    ax.add_patch(arc_w)
    ax.text(241, 203.5, r"$b_1\!\oplus\!b_2{=}1$", color=HI_COL, ha="center", va="center",
            fontsize=7.2, fontweight="bold",
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.7}, zorder=4)

    for key in ("x1", "x2", "z1"):
        col = X_COL if key[0] == "x" else Z_COL
        fired = key == "x1"
        node(ax, wpos[key], f"${key[0]}_{key[1]}$", "s", 132, col,
             col if fired else "white", text_color="white" if fired else col, fontsize=8.2)
    for key, marg, ox, oy in [("b1", "0.9", -15.5, -1), ("b2", "0.1", 14.5, 9.5)]:
        node(ax, wpos[key], f"$b_{key[1]}$", "D", 142, B_COL, B_FILL, text_color=B_COL, fontsize=8.2, lw=1.05)
        x, y = wpos[key]
        ax.text(x + ox, y + oy, marg, color=B_COL, ha="center", va="center", fontsize=7.6)
    node(ax, wpos["c"], "$c$", "o", 118, X_COL, "white", text_color=X_COL, fontsize=7.9)

    # Subtle vertical divider
    line(ax, (342, 150), (342, 232), RULE, 0.65)

    # Right: Between-column (b1->z1, b2->z2, L_Z = b1)
    ax.text(435, 156, "Between-column", color=MUTED, ha="center", va="center",
            fontsize=8.0, fontweight="bold")

    pos = {
        "b1": (392, 193), "x1": (421, 173), "b2": (450, 193),
        "x2": (477, 173), "c": (502, 193),
        "a1": (368, 219), "z1": (392, 219),
        "z2": (450, 219), "a2": (474, 219),
    }
    for path in [("b1", "x1", "b2", "x2", "c"), ("b1", "z1", "a1"), ("b2", "z2", "a2")]:
        ax.plot(*zip(*(pos[k] for k in path)), color=MUTED, lw=1.1, zorder=2)

    arc = FancyArrowPatch(
        (400, 196), (442, 196),
        connectionstyle="arc3,rad=0.42",
        arrowstyle="<->", mutation_scale=6.2,
        color=HI_COL, lw=1.15, ls="--", zorder=3,
    )
    ax.add_patch(arc)
    ax.text(421, 212, r"$b_1\!\oplus\!b_2{=}1$", color=HI_COL, ha="center", va="center",
            fontsize=7.3, fontweight="bold")

    for key in ("x1", "x2", "z1", "z2"):
        col = X_COL if key[0] == "x" else Z_COL
        fired = key in ("x1", "z2")
        node(ax, pos[key], f"${key[0]}_{key[1]}$", "s", 132, col,
             col if fired else "white", text_color="white" if fired else col, fontsize=8.2)
    for key, marg, ox, oy in [("b1", "0.9", -15.5, -1), ("b2", "0.1", 15.5, 4)]:
        node(ax, pos[key], f"$b_{key[1]}$", "D", 142, B_COL, B_FILL, text_color=B_COL, fontsize=8.2, lw=1.05)
        x, y = pos[key]
        ax.text(x + ox, y + oy, marg, color=B_COL, ha="center", va="center", fontsize=7.6)
    for key, lbl, col in [("a1", "$a_1$", Z_COL), ("a2", "$a_2$", Z_COL), ("c", "$c$", X_COL)]:
        node(ax, pos[key], lbl, "o", 118, col, "white", text_color=col, fontsize=7.9)

    ax.text(421, 232, r"$\ell_Z = b_1$", color=MUTED, ha="center", va="center", fontsize=7.9)


def main():
    fig = plt.figure(figsize=(522 / 72, 240 / 72))
    ax = fig.add_axes((0, 0, 1, 1), xlim=(0, 522), ylim=(240, 0))
    ax.axis("off")

    # Subtle layout dividers
    line(ax, (169, 4), (169, 236), RULE, 0.65)
    line(ax, (180, 129), (520, 129), RULE, 0.65)

    draw_sectors(ax)
    draw_pipeline(ax)
    draw_limitation(ax)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, metadata={"CreationDate": None})
    plt.close(fig)
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    main()
