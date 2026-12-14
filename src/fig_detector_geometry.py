#!/usr/bin/env python3
"""
fig_detector_geometry.py

Transmission synchrotron XRD geometry on the planar GE 41RT detector
(data/reference/det0.poni + mask.edf + one 2D .tif frame):

  a  Oblique schematic of the primary beam, specimen, 11.9 deg complete cone,
     and 409.6 x 409.6 mm planar detector at L = 972.8 mm.
  b  Recorded 2D diffractogram with pixel mask and calibrated 2-theta contours
     (3.0, 4.17, 11.05, 11.9, and 13.0 deg).
  c  Solid angle subtended at the specimen by one pixel,
     Delta_Omega = (p^2 / L^2) cos^3(2theta).

Usage:
    python src/fig_detector_geometry.py --tif /path/to/frame.tif
"""
from __future__ import annotations

import argparse
import math
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import PowerNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Polygon, Rectangle

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
import paths


# style and geometry constants
MM = 1.0 / 25.4
WIDTH_MM = 183.0
HEIGHT_MM = 92.0
DEFAULT_FORMATS = ("pdf", "png")
PNG_DPI = 600

FONT = ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"]
FS = 7.0        # labels
FS_S = 6.0      # ticks, key, secondary notes
FS_L = 8.0      # panel letters

RC = {
    "font.family": "sans-serif",
    "font.sans-serif": FONT,
    "font.size": FS,
    "mathtext.fontset": "custom",   # maths in the same face as the text
    "mathtext.rm": FONT[0],
    "mathtext.it": f"{FONT[0]}:italic",
    "mathtext.bf": f"{FONT[0]}:bold",
    "mathtext.fallback": "cm",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
    "axes.linewidth": 0.5,
    "axes.labelsize": FS,
    "axes.labelpad": 2.0,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.labelsize": FS_S,
    "ytick.labelsize": FS_S,
    "xtick.major.width": 0.5,
    "ytick.major.width": 0.5,
    "xtick.major.size": 2.0,
    "ytick.major.size": 2.0,
    "xtick.major.pad": 1.5,
    "ytick.major.pad": 1.5,
    "legend.fontsize": FS_S,
    "legend.frameon": False,
    "lines.linewidth": 0.5,
    "lines.solid_capstyle": "butt",
}

INK = "#000000"
WHITE = "#FFFFFF"
SOFT_WHITE = "#D8D8D8"
GREY = "#6E6E6E"
LIGHT = "#B4B4B4"
GREEN = "#1FA33A"        # single accent: beam, cone, alpha-Ti 100
BRIGHT_GREEN = "#39E75F" # high-contrast accent on dark 2D detector frame
CONE = "#9ED9A8"         # cone fill (used with alpha)
MASK = "#3B4A5A"
CUBE = ("#D9D9D9", "#C4C4C4", "#EDEDED")

DASH = (0, (3.2, 2.0))
DOT = (0, (0.9, 1.5))

# calibrated geometry (data/reference/det0.poni)
L_MM = 972.8           # specimen-detector distance (mm)
W2 = 204.8             # detector half-width (2048 * 0.2 mm / 2)
PIXEL_MM = 0.2         # pixel pitch p (mm)
WAVELENGTH_PM = 18.39  # 67.42 keV
TTH_LO, TTH_HI = 3.0, 13.0


def apply_style() -> None:
    from matplotlib import font_manager
    have = {f.name for f in font_manager.fontManager.ttflist}
    face = next((f for f in FONT if f in have), "DejaVu Sans")
    rc = dict(RC)
    rc.update({"font.sans-serif": [face] + [f for f in FONT if f != face],
               "mathtext.rm": face, "mathtext.it": f"{face}:italic",
               "mathtext.bf": f"{face}:bold", "mathtext.sf": face})
    mpl.rcParams.update(rc)


def R(ang_deg: float) -> float:
    """Ring radius on a flat detector normal to the beam (mm)."""
    return L_MM * math.tan(math.radians(ang_deg))


def letter(ax: plt.Axes, s: str, x: float = 0.0, y: float = 1.0, dx: float = -2.0,
           dy: float = 0.0) -> None:
    ax.annotate(s, xy=(x, y), xycoords="axes fraction", xytext=(dx, dy),
                textcoords="offset points", fontsize=FS_L, fontweight="bold",
                ha="right", va="top", annotation_clip=False)


def select_representative_tif(meta_csv: Path) -> tuple[Path, dict]:
    """Pick a smooth, high-SNR multiphase (alpha + beta + gamma-Fe) AM 2D .tif."""
    if not meta_csv.exists():
        raise SystemExit(
            f"Missing {meta_csv}. Pass --tif /path/to/2d_frame.tif "
            "(or run src/integrate_real.py first to build data/real/real_meta_2theta.csv)."
        )
    meta = pd.read_csv(meta_csv)
    cand = meta[
        (meta["group"] == "V")
        & (meta["WgtFrac_1"] > 0.55)
        & (meta["WgtFrac_2"] > 0.12)
        & (meta["max_spikiness"] < 1.20)
    ].sort_values("i_max", ascending=False)
    if len(cand) == 0:
        cand = meta.sort_values("i_max", ascending=False)
    for _, row in cand.iterrows():
        p = Path(str(row["tif"]))
        if p.exists():
            return p, row.to_dict()
    raise FileNotFoundError("No accessible raw 2D .tif found from real_meta_2theta.csv")


def load_2d_frame_and_geometry(poni_path: Path, mask_path: Path, tif_path: Path):
    """Load pyFAI geometry, pixel mask and the 2D .tif."""
    import fabio
    import pyFAI

    ai = pyFAI.load(str(poni_path))
    mask = fabio.open(str(mask_path)).data != 0
    img = np.nan_to_num(fabio.open(str(tif_path)).data.astype(np.float64))

    fit2d = ai.getFit2D()
    cx_px = float(fit2d["centerX"])
    cy_px = float(fit2d["centerY"])
    try:
        tth_deg = np.rad2deg(ai.center_array(img.shape, unit="2th_rad"))
    except Exception:
        tth_deg = np.rad2deg(ai.twoThetaArray(img.shape))

    ny, nx = img.shape
    x_mm = (np.arange(nx) - cx_px) * PIXEL_MM
    y_mm = (np.arange(ny) - cy_px) * PIXEL_MM
    extent_mm = (
        float(x_mm[0] - 0.5 * PIXEL_MM), float(x_mm[-1] + 0.5 * PIXEL_MM),
        float(y_mm[0] - 0.5 * PIXEL_MM), float(y_mm[-1] + 0.5 * PIXEL_MM),
    )
    return img, mask, tth_deg, x_mm, y_mm, extent_mm, (cx_px, cy_px)


# panel a: oblique projection (screen = z * KZ + x * EX + y * (0, 1))
KZ = 0.60
EX = np.array([0.46, -0.15])


def P(x, y, z) -> np.ndarray:
    x, y, z = (np.asarray(v, dtype=float) for v in (x, y, z))
    return np.stack([z * KZ + x * EX[0], y + x * EX[1]], axis=-1)


def ring_xy(ang_deg: float, n: int = 721) -> tuple[np.ndarray, np.ndarray]:
    phi = np.linspace(0.0, 2.0 * np.pi, n)
    r = R(ang_deg)
    return r * np.cos(phi), r * np.sin(phi)


def hull(pts: np.ndarray) -> np.ndarray:
    """Convex hull (Andrew's monotone chain)."""
    p = sorted(map(tuple, pts))
    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    lo, up = [], []
    for q in p:
        while len(lo) >= 2 and cross(lo[-2], lo[-1], q) <= 0:
            lo.pop()
        lo.append(q)
    for q in reversed(p):
        while len(up) >= 2 and cross(up[-2], up[-1], q) <= 0:
            up.pop()
        up.append(q)
    return np.array(lo[:-1] + up[:-1])


def beam(ax, a, b, lw=2.2, z=6) -> None:
    xs, ys = [a[0], b[0]], [a[1], b[1]]
    ax.plot(xs, ys, color=GREEN, lw=lw, zorder=z, solid_capstyle="round")
    ax.plot(xs, ys, color=INK, lw=lw * 0.2, zorder=z + 0.1, solid_capstyle="round")


def draw_schematic(ax: plt.Axes) -> None:
    ax.set_aspect("equal")
    ax.axis("off")
    zd = L_MM

    # detector plane
    c = P([-W2, W2, W2, -W2], [-W2, -W2, W2, W2], [zd] * 4)
    ax.add_patch(Polygon(c, closed=True, facecolor="white", edgecolor=INK, lw=0.6, zorder=1))

    # 4.17 deg (alpha-Ti 100) and 13 deg rings
    x, y = ring_xy(4.17)
    ax.plot(*P(x, y, zd).T, color=INK, lw=0.5, ls=DASH, zorder=2)
    x, y = ring_xy(TTH_HI)
    inside = (np.abs(x) <= W2) & (np.abs(y) <= W2)
    q = P(x, y, zd)
    ax.plot(*np.where(inside[:, None], q, np.nan).T, color=INK, lw=0.5, ls=DASH, zorder=2)
    ax.plot(*np.where(~inside[:, None], q, np.nan).T, color=LIGHT, lw=0.5, ls=DOT, zorder=2)

    # 11.9 deg complete-ring cone
    x, y = ring_xy(11.90)
    base = P(x, y, zd)
    apex = P(0, 0, 0)
    ax.add_patch(Polygon(hull(np.vstack([apex[None], base])), closed=True,
                         facecolor=CONE, edgecolor="none", alpha=0.32, zorder=3))
    ax.plot(*base.T, color=GREEN, lw=0.6, zorder=4)

    z0 = -520.0
    beam(ax, P(0, 0, z0), apex, lw=2.4)
    beam(ax, apex, P(0, 0, zd), lw=1.6)
    for phi in (95.0, 215.0, 330.0):
        t = math.radians(phi)
        end = P(R(11.90) * math.cos(t), R(11.90) * math.sin(t), zd)
        beam(ax, apex, end, lw=1.0, z=5)
        ax.plot(*end, "o", ms=2.2, mfc=GREEN, mec=INK, mew=0.3, zorder=7)
    bs = P(0, 0, zd)
    ax.plot(*bs, "o", ms=2.6, mfc=INK, mec=INK, zorder=8)

    # specimen cube (painter's order)
    s = 38.0
    view = np.array([1.0, -EX[1], -EX[0] / KZ])
    view /= np.linalg.norm(view)
    faces = []
    for axis in range(3):
        for sign in (-1, 1):
            n = np.zeros(3); n[axis] = sign
            if n @ view <= 0:
                continue
            u, v = [i for i in range(3) if i != axis]
            quad = []
            for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
                p3 = np.zeros(3); p3[axis] = sign * s; p3[u] = a * s; p3[v] = b * s
                quad.append(P(*p3))
            faces.append((axis, np.array(quad)))
    for axis, quad in faces:
        ax.add_patch(Polygon(quad, closed=True, facecolor=CUBE[axis], edgecolor=INK,
                             lw=0.5, zorder=9, joinstyle="round"))

    top = P(0, R(11.90), zd) - apex
    a_top = math.atan2(top[1], top[0])
    rr = 190.0
    t = np.linspace(0.0, a_top, 50)
    ax.plot(apex[0] + rr * np.cos(t), apex[1] + rr * np.sin(t), color=INK, lw=0.5, zorder=10)
    ax.text(apex[0] + (rr + 18) * math.cos(a_top * 0.5), apex[1] + (rr + 18) * math.sin(a_top * 0.5),
            "2$\\theta$", ha="left", va="center", fontsize=FS, zorder=10)

    t = math.radians(150.0)
    r_end = P(R(11.90) * math.cos(t), R(11.90) * math.sin(t), zd)
    ax.annotate("", xy=r_end, xytext=bs,
                arrowprops=dict(arrowstyle="-|>", lw=0.5, color=INK, mutation_scale=5,
                                shrinkA=1.5, shrinkB=0), zorder=8)
    mid = 0.5 * (bs + r_end)
    ax.text(mid[0] - 4, mid[1] - 6, "$R$", ha="right", va="top", fontsize=FS, zorder=8)

    pb = P(0, 0, z0)
    ax.text(pb[0], 22, "Primary beam", ha="left", va="bottom", fontsize=FS)
    ax.text(pb[0], -22, f"$\\lambda$ = {WAVELENGTH_PM:.2f} pm", ha="left",
            va="top", fontsize=FS_S, color=GREY)
    sp = P(0, -s, -s)
    ax.text(apex[0] - 4, sp[1] - 26, "Specimen", ha="center", va="top", fontsize=FS)

    lo = P(0, -R(11.90), zd)
    e = apex + 0.40 * (lo - apex)
    ax.plot([e[0], e[0] + 10], [e[1] - 3, e[1] - 70], color=INK, lw=0.4, zorder=10)
    ax.text(e[0] + 12, e[1] - 72, "Diffraction cone, 2$\\theta$ = 11.9°\n(largest complete ring)",
            ha="center", va="top", fontsize=FS, linespacing=1.15)

    dl = P(0, -W2, zd)
    ax.text(dl[0], dl[1] - 46, "Detector\n409.6 × 409.6 mm", ha="center", va="top",
            fontsize=FS, linespacing=1.15)

    tx = P(W2, 0, zd)[0] + 22
    t = math.radians(20.0)
    a4 = P(R(4.17) * math.cos(t), R(4.17) * math.sin(t), zd)
    ax.plot([a4[0], tx - 4], [a4[1], a4[1] + 40], color=INK, lw=0.4, zorder=10)
    ax.text(tx, a4[1] + 40, "4.17°: α-Ti 100", ha="left", va="center", fontsize=FS)
    t = math.radians(-42.0)
    cr = P(R(TTH_HI) * math.cos(t), R(TTH_HI) * math.sin(t), zd)
    ax.plot([cr[0], tx - 4], [cr[1], cr[1] - 26], color=INK, lw=0.4, zorder=10)
    ax.text(tx, cr[1] - 26, "13°:\ncorners only", ha="left", va="center",
            fontsize=FS, linespacing=1.12)

    ax.text(pb[0], 150, "Ring radius  $R = L\\,\\tan 2\\theta$", ha="left", va="center",
            fontsize=FS)

    yd = P(0, -W2, zd)[1] - 120
    x0, x1 = apex[0], bs[0]
    for xx in (x0, x1):
        ax.plot([xx, xx], [yd - 9, yd + 9], color=INK, lw=0.5)
    ax.annotate("", xy=(x1, yd), xytext=(x0, yd),
                arrowprops=dict(arrowstyle="<|-|>", lw=0.5, color=INK, mutation_scale=5,
                                shrinkA=0, shrinkB=0))
    ax.text(0.5 * (x0 + x1), yd, "$L$ = 972.8 mm", ha="center", va="center", fontsize=FS,
            bbox=dict(boxstyle="square,pad=0.3", fc="white", ec="none"))

    ax.set_xlim(pb[0] - 4, P(W2, 0, zd)[0] + 220)
    ax.set_ylim(yd - 16, P(-W2, W2, zd)[1] + 30)


# panel b: recorded 2D diffractogram
RINGS = [  # (2theta, frame color, legend color, linestyle, linewidth, key text)
    (TTH_LO, WHITE, INK, DASH, 0.7, "3° and 13°: integration limits"),
    (4.17, BRIGHT_GREEN, GREEN, "solid", 0.9, "4.17°: α-Ti 100"),
    (11.05, SOFT_WHITE, INK, DOT, 0.9, "11.05°: refinement limit"),
    (11.90, WHITE, INK, "solid", 0.7, "11.9°: largest complete ring"),
    (TTH_HI, WHITE, INK, DASH, 0.7, None),
]


def draw_frame(ax, img, mask, tth_deg, x_mm, y_mm, extent_mm) -> None:
    img_ds = 0.25 * (img[0::2, 0::2] + img[1::2, 0::2] + img[0::2, 1::2] + img[1::2, 1::2])
    mask_ds = mask[0::2, 0::2] | mask[1::2, 0::2] | mask[0::2, 1::2] | mask[1::2, 1::2]
    tth_ds = 0.25 * (tth_deg[0::2, 0::2] + tth_deg[1::2, 0::2]
                     + tth_deg[0::2, 1::2] + tth_deg[1::2, 1::2])
    x_ds = 0.5 * (x_mm[0::2] + x_mm[1::2])
    y_ds = 0.5 * (y_mm[0::2] + y_mm[1::2])

    valid = img_ds[~mask_ds]
    vmin, vmax = np.percentile(valid, [5.0, 99.7])
    ax.imshow(np.clip(img_ds, vmin, vmax), origin="lower", extent=extent_mm, cmap="gray",
              norm=PowerNorm(gamma=0.45, vmin=vmin, vmax=vmax), interpolation="bilinear",
              zorder=1)
    rgba = np.zeros((*mask_ds.shape, 4), dtype=np.float32)
    rgba[mask_ds, :3] = mpl.colors.to_rgb(MASK)
    rgba[mask_ds, 3] = 0.92
    ax.imshow(rgba, origin="lower", extent=extent_mm, interpolation="nearest", zorder=2)

    x0, x1, y0, y1 = extent_mm
    ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, edgecolor=INK,
                           lw=0.6, zorder=5))

    phi = np.linspace(0.0, 2.0 * np.pi, 1441)
    xc, yc = R(TTH_HI) * np.cos(phi), R(TTH_HI) * np.sin(phi)
    out = (xc < x0) | (xc > x1) | (yc < y0) | (yc > y1)
    ax.plot(np.where(out, xc, np.nan), np.where(out, yc, np.nan), ls=DOT, lw=0.5,
            color=LIGHT, zorder=4)

    for ang, col, _, ls, lw, _ in RINGS:
        ax.contour(x_ds, y_ds, tth_ds, levels=[ang], colors=[col], linestyles=[ls],
                   linewidths=[lw], zorder=4)

    ys = y0 - 14.0
    ax.plot([x0, x0 + 100.0], [ys, ys], color=INK, lw=1.0)
    ax.text(x0 + 50.0, ys - 6.0, "100 mm", ha="center", va="top", fontsize=FS_S)

    handles = [Line2D([], [], color=lcol, ls=ls, lw=lw) for _, _, lcol, ls, lw, t in RINGS if t]
    labels = [t for *_, t in RINGS if t]
    handles.append(Patch(facecolor=MASK, edgecolor="none"))
    labels.append("Masked pixels (beamstop)")
    ax.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.0, 0.0), ncol=1,
              handlelength=2.0, handletextpad=0.6, labelspacing=0.3, borderaxespad=0.0,
              borderpad=0.0)

    reach = R(TTH_HI) + 3.0
    ax.set_xlim(-reach, reach)
    ax.set_ylim(min(-reach, y0 - 50.0), reach)
    ax.set_aspect("equal", adjustable="box")
    ax.axis("off")


# panel c: pixel solid angle
def draw_solid_angle(ax: plt.Axes) -> None:
    ax.set_xlim(0.0, 108.0)
    ax.set_ylim(0.0, 30.0)
    ax.set_aspect("equal", adjustable="box")
    ax.set_anchor("W")
    ax.axis("off")

    sx, sy = 6.0, 4.0
    px, lo, hi = 34.0, 16.0, 24.0
    mid = 0.5 * (lo + hi)
    ax.plot([sx, px + 3.0], [sy, sy], color=GREY, lw=0.5, ls=DASH)
    ax.plot([px, px], [1.0, 28.0], color=LIGHT, lw=0.6)
    ax.add_patch(Polygon([(sx, sy), (px, lo), (px, hi)], closed=True, facecolor=CONE,
                         alpha=0.45, edgecolor=GREEN, lw=0.5, zorder=2))
    ax.plot([px, px], [lo, hi], color=INK, lw=1.8, zorder=4)
    ax.plot(sx, sy, "o", ms=2.2, color=INK, zorder=5)

    ux, uy = px - sx, mid - sy
    n = math.hypot(ux, uy); ux, uy = ux / n, uy / n
    h = 0.5 * (hi - lo) * ux                       # p cos 2theta, normal to the ray
    ax.plot([px + h * uy, px - h * uy], [mid - h * ux, mid + h * ux], color=GREEN,
            lw=1.2, zorder=5)
    ax.annotate("", xy=(px + 7.5, mid), xytext=(px, mid),
                arrowprops=dict(arrowstyle="-|>", color=INK, lw=0.5, mutation_scale=4,
                                shrinkA=0, shrinkB=0))
    ax.text(px + 7.5, mid - 0.9, "$\\hat{n}$", ha="center", va="top", fontsize=FS)
    ax.plot([px, px + 7.5 * ux], [mid, mid + 7.5 * uy], color=INK, lw=0.5, ls=DOT)
    ax.text(px + 8.2 * ux + 0.4, mid + 8.2 * uy, "2$\\theta$", ha="left", va="center",
            fontsize=FS_S)

    ax.text(sx + 5.5, sy + 3.3, "$\\Delta\\Omega$", ha="left", va="center", fontsize=FS,
            color=INK)
    ax.text(0.5 * (sx + px) - 1.0, 0.5 * (sy + mid) + 1.2, "$r$", ha="right", va="bottom",
            fontsize=FS)
    ax.text(px - 1.0, hi + 0.6, "pixel, $p \\times p$", ha="right", va="bottom", fontsize=FS)

    f13 = math.cos(math.radians(TTH_HI)) ** 3
    ax.text(49.0, 19.5,
            "$\\Delta\\Omega = \\dfrac{p^{2}\\cos 2\\theta}{r^{2}} = \\dfrac{p^{2}}{L^{2}}\\,\\cos^{3} 2\\theta$",
            ha="left", va="center", fontsize=FS)
    ax.text(49.0, 6.5,
            f"$\\Delta\\Omega(0)$ = {(PIXEL_MM / L_MM) ** 2 * 1e8:.2f} × 10$^{{-8}}$ sr   "
            f"($\\cos^{{3}} 13^\\circ$ = {f13:.3f})",
            ha="left", va="center", fontsize=FS_S, color=GREY)


def make_figure(img, mask, tth_deg, x_mm, y_mm, extent_mm) -> plt.Figure:
    apply_style()
    fig = plt.figure(figsize=(WIDTH_MM * MM, HEIGHT_MM * MM))
    outer = fig.add_gridspec(1, 2, width_ratios=[1.66, 1.0], wspace=0.12,
                             left=0.02, right=0.995, top=0.985, bottom=0.04)
    left = outer[0].subgridspec(2, 1, height_ratios=[2.55, 0.95], hspace=0.08)

    ax_a = fig.add_subplot(left[0])
    draw_schematic(ax_a)
    letter(ax_a, "a", dx=0.0)

    ax_b = fig.add_subplot(outer[1])
    draw_frame(ax_b, img, mask, tth_deg, x_mm, y_mm, extent_mm)
    letter(ax_b, "b", dx=0.0)

    ax_c = fig.add_subplot(left[1])
    draw_solid_angle(ax_c)
    letter(ax_c, "c", dx=0.0)
    return fig


def build_detector_geometry_figure(
    poni_path: Path,
    mask_path: Path,
    tif_path: Path,
    out_dir: Path,
    *,
    formats: tuple[str, ...] = DEFAULT_FORMATS,
    manuscript_figs: Path | None = None,
) -> list[Path]:
    img, mask, tth_deg, x_mm, y_mm, extent_mm, (cx_px, cy_px) = load_2d_frame_and_geometry(
        poni_path, mask_path, tif_path
    )
    fig = make_figure(img, mask, tth_deg, x_mm, y_mm, extent_mm)

    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    stem = "fig_detector_geometry"
    for ext in formats:
        ext_c = ext.lstrip(".").lower()
        target = out_dir / f"{stem}.{ext_c}"
        kw: dict[str, object] = {"bbox_inches": "tight", "pad_inches": 0.02, "facecolor": "white"}
        if ext_c in ("png", "tif", "tiff", "jpg", "jpeg"):
            kw["dpi"] = PNG_DPI
        fig.savefig(target, **kw)
        written.append(target)

    if manuscript_figs is not None:
        pdf_src = out_dir / f"{stem}.pdf"
        if not pdf_src.exists():
            fig.savefig(pdf_src, bbox_inches="tight", pad_inches=0.02, facecolor="white")
            written.append(pdf_src)
        manuscript_figs.mkdir(parents=True, exist_ok=True)
        pdf_dst = manuscript_figs / f"{stem}.pdf"
        shutil.copy2(pdf_src, pdf_dst)
        written.append(pdf_dst)

    plt.close(fig)
    print(
        f"fig_detector_geometry summary:\n"
        f"  2D frame        : {tif_path}\n"
        f"  beam center     : ({cx_px:.1f}, {cy_px:.1f}) px\n"
        f"  masked fraction : {mask.mean():.4f}\n"
        f"  arctan(W/2 / L) : {math.degrees(math.atan(W2 / L_MM)):.2f} deg\n"
        f"  Delta_Omega(0)  : {(PIXEL_MM / L_MM) ** 2:.3e} sr"
    )
    return written


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Render planar detector transmission geometry figure.")
    ap.add_argument("--poni", type=Path, default=paths.PONI)
    ap.add_argument("--mask", type=Path, default=paths.MASK)
    ap.add_argument("--tif", type=Path, default=None,
                    help="Optional explicit 2D .tif; defaults to a high-SNR multiphase AM frame.")
    ap.add_argument("--out-dir", type=Path, default=paths.RESULTS / "figures")
    ap.add_argument("--manuscript-figs", type=Path, default=None,
                    help="Optional directory for synced figure PDFs (default: disabled).")
    ap.add_argument("--no-sync-manuscript", action="store_true")
    ap.add_argument("--formats", nargs="+", default=list(DEFAULT_FORMATS))
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    tif_path = args.tif if args.tif is not None else select_representative_tif(paths.REAL_META)[0]
    ms_dir = None if args.no_sync_manuscript else args.manuscript_figs
    written = build_detector_geometry_figure(
        args.poni, args.mask, tif_path, args.out_dir,
        formats=tuple(args.formats), manuscript_figs=ms_dir,
    )
    print("wrote -> " + ", ".join(str(p) for p in written))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())