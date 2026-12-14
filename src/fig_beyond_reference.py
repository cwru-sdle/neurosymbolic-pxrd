#!/usr/bin/env python3
"""
fig_beyond_reference.py

Figures for the two studies in results/beyond_reference/:

  1. fig_v14_quench  -- 0.16 s (6.25 Hz) rapid quench of LPBF Ti-6Al-4V
                        (run V1-4, 240 frames over 38.4 s; reads v14_afap_016s_results.csv).
  2. fig_v32_cycles  -- three solutionizing holds at 1323 K on one LPBF specimen
                        (run V3-2, 1,510 patterns, no reference labels; thermal/phase
                        history and CCT diagram from v32_cycles_results.csv).

Usage:
    python src/fig_beyond_reference.py
    python src/fig_beyond_reference.py --only v32
    python src/fig_beyond_reference.py --out-dir /tmp/figs
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
try:
    import paths  # project path registry (optional when --data-dir etc. are given)
except ImportError:  # pragma: no cover
    paths = None


# style
MM = 1.0 / 25.4
WIDTH_MM = 183.0
HEIGHT_MM = {"v14": 122.0, "v32": 88.0}
DEFAULT_FORMATS = ("pdf", "png", "svg")
PNG_DPI = 600

SIZES = {"base": 8.0, "small": 7.0, "letter": 9.0}

RC = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
    "mathtext.default": "regular",
    "font.size": SIZES["base"],
    "axes.labelsize": SIZES["base"],
    "axes.titlesize": SIZES["base"],
    "axes.titleweight": "normal",
    "axes.titlelocation": "left",
    "axes.titlepad": 4.0,
    "axes.labelpad": 2.5,
    "axes.linewidth": 0.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.labelsize": SIZES["small"],
    "ytick.labelsize": SIZES["small"],
    "xtick.direction": "out",
    "ytick.direction": "out",
    "xtick.major.size": 2.8,
    "ytick.major.size": 2.8,
    "xtick.minor.size": 1.6,
    "ytick.minor.size": 1.6,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.minor.width": 0.45,
    "ytick.minor.width": 0.45,
    "xtick.major.pad": 2.0,
    "ytick.major.pad": 2.0,
    "legend.fontsize": SIZES["small"],
    "legend.frameon": False,
    "legend.handlelength": 1.6,
    "legend.handletextpad": 0.5,
    "legend.borderaxespad": 0.3,
    "legend.labelspacing": 0.3,
    "lines.linewidth": 1.0,
    "lines.solid_capstyle": "round",
    "savefig.dpi": PNG_DPI,
}

COLORS = {
    "model": "#D2452B",        # decoder trajectory (focal series)
    "ref": "#5F6670",          # single-frame Rietveld reference
    "ink": "#1D2127",          # text, black-ish lines
    "guide": "#9AA1AA",        # event lines, dashed reference levels
    "beta_only": "#8C939C",    # W_V before any alpha forms
    "stage1": "#2F5597",       # Stage I partitionless growth
    "stage2": "#D2452B",       # Stage II V partitioning
    "stage1_bg": "#EAF0F8",
    "stage2_bg": "#FBEDEA",
    "noref_bg": "#F3F4F6",     # window the reference never covered
    "beam_bg": "#E3E6EA",      # beam loss
    # one blue ramp for the ordinal hold time: 60 s -> 300 s -> 1.8 ks
    "cycle": {1: "#5E9FD8", 2: "#2A62A8", 3: "#0B2A5B"},
}

# Numbers the analysis reports that the figure quotes but does not recompute.
QUOTED = {
    "quench_rate_K_per_s": -48.5,   # initial quench ramp, analyze_beyond_reference.py
    "nominal_W_V": 0.0386,          # alloy V mass fraction
    "stage2_start_frame": 90,       # frame the text uses as Stage II start
    "hold_T_K": 1323.0,
}

CCT_FRACTIONS = (0.05, 0.20, 0.50)
CCT_MARKERS = {0.05: "o", 0.20: "s", 0.50: "D"}


def apply_style() -> None:
    mpl.rcParams.update(RC)


def panel_letter(ax, letter, x_pt=-30.0, y_pt=3.0):
    ax.annotate(letter, xy=(0, 1), xycoords="axes fraction",
                xytext=(x_pt, y_pt), textcoords="offset points",
                fontsize=SIZES["letter"], fontweight="bold", color=COLORS["ink"],
                ha="left", va="bottom", annotation_clip=False)


def note(ax, x, y, text, color=None, **kw):
    kw.setdefault("ha", "left")
    kw.setdefault("va", "center")
    return ax.text(x, y, text, fontsize=SIZES["small"],
                   color=color or COLORS["ink"], **kw)


def save_figure(fig, stem, out_dir, formats=DEFAULT_FORMATS, manuscript_figs=None):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for ext in formats:
        ext = ext.lstrip(".").lower()
        target = out_dir / f"{stem}.{ext}"
        fig.savefig(target, bbox_inches="tight", pad_inches=0.03, facecolor="white",
                    dpi=PNG_DPI if ext in ("png", "tif", "tiff", "jpg", "jpeg") else None)
        written.append(target)
    if manuscript_figs is not None:
        pdf_src = out_dir / f"{stem}.pdf"
        if not pdf_src.exists():
            fig.savefig(pdf_src, bbox_inches="tight", pad_inches=0.03, facecolor="white")
            written.append(pdf_src)
        manuscript_figs = Path(manuscript_figs)
        manuscript_figs.mkdir(parents=True, exist_ok=True)
        shutil.copy2(pdf_src, manuscript_figs / f"{stem}.pdf")
        written.append(manuscript_figs / f"{stem}.pdf")
    plt.close(fig)
    return written


# V1-4 rapid quench
def v14_numbers(df: pd.DataFrame) -> dict:
    """Quench milestones and stage summary values from the V1-4 table."""
    q = df[df["is_quench_burst"].astype(bool)].sort_values("Frame_number").reset_index(drop=True)
    onset = q.index[q["stage"] == "stage1_partitionless"]
    half = q.index[q["f_alpha"] >= 0.50]
    i_on = int(onset[0]) if len(onset) else 59
    i_half = int(half[0]) if len(half) else 83
    i_s2 = min(QUOTED["stage2_start_frame"], len(q) - 1)
    good = q["good_beam"].astype(bool)
    bad = q.loc[~good, "t_s"]
    conv = q[(q["ref_status"] == "converged") & good & q["ref_f_alpha"].notna()]
    wv1 = q["W_V_beta_good"].to_numpy()[i_on:i_half + 1]
    n = dict(
        q=q, i_on=i_on, i_half=i_half, i_s2=i_s2,
        t_on=float(q.at[i_on, "t_s"]),
        dt_inc=float(q.at[i_on, "t_from_quench_s"]),
        T_on=float(q.at[i_on, "T_K"]),
        t_half=float(q.at[i_half, "t_s"]),
        T_half=float(q.at[i_half, "T_K"]),
        T_beta=float(np.nanmedian(q.loc[:9, "T_K_good"])),
        t_bd0=float(bad.min()) if len(bad) else np.nan,
        t_bd1=float(bad.max()) if len(bad) else np.nan,
        mae=float(np.abs(conv["f_alpha_good"] - conv["ref_f_alpha"]).mean()),
        n_conv=int(len(conv)),
        wv1_lo=float(np.nanpercentile(wv1, 10)),
        wv1_hi=float(np.nanpercentile(wv1, 90)),
        wv2_0=float(q.at[i_s2, "W_V_beta"]),
        wv2_1=float(q["W_V_beta"].iloc[-1]),
        T2_0=float(q.at[i_s2, "T_K"]),
        T2_1=float(q["T_K"].iloc[-1]),
    )
    n["dt_half"] = n["t_half"] - n["t_on"]
    n["t_dep"] = n["t_on"] - n["dt_inc"]
    return n


def build_v14_quench(df: pd.DataFrame):
    apply_style()
    n = v14_numbers(df)
    q = n["q"]
    t = q["t_s"].to_numpy()
    good = q["good_beam"].astype(bool).to_numpy()
    T = q["T_K_good"].to_numpy()
    fa = q["f_alpha_good"].to_numpy()
    wv = q["W_V_beta_good"].to_numpy()
    ref = q[q["ref_T_K"].notna()]
    cens = q[q["ref_status"] == "censored_init_artifact"]
    conv = q[q["ref_status"].isin(["transition", "converged"]) & good & q["ref_f_alpha"].notna()]

    fig, (aa, ab, ac) = plt.subplots(
        3, 1, sharex=True, figsize=(WIDTH_MM * MM, HEIGHT_MM["v14"] * MM),
        gridspec_kw=dict(height_ratios=[1.0, 1.0, 1.08], hspace=0.30))
    fig.subplots_adjust(left=0.085, right=0.985, top=0.955, bottom=0.075)

    for ax in (aa, ab, ac):
        if np.isfinite(n["t_bd0"]):
            ax.axvspan(n["t_bd0"] - 0.08, n["t_bd1"] + 0.08, color=COLORS["beam_bg"], lw=0, zorder=0)
        ax.axvline(n["t_on"], color=COLORS["guide"], lw=0.6, ls=(0, (2.5, 1.5)), zorder=1)
    for ax in (ab, ac):
        ax.axvline(n["t_half"], color=COLORS["guide"], lw=0.6, ls=":", zorder=1)

    # panel a: temperature
    aa.axvspan(0.0, n["t_on"], color=COLORS["noref_bg"], lw=0, zorder=0)
    aa.plot(ref["t_s"], ref["ref_T_K"], "o", ms=2.0, mfc="white", mec=COLORS["ref"],
            mew=0.5, zorder=3)
    aa.plot(t, T, "-", color=COLORS["model"], lw=1.25, zorder=4)
    note(aa, 0.35, 0.10, "No reference refinement", COLORS["ref"],
         transform=aa.get_xaxis_transform(), va="bottom")
    note(aa, n["t_dep"] + 2.6, n["T_beta"] - 10.0,
         f"Quench from {n['T_beta']:.0f} K\nat "
         f"{QUOTED['quench_rate_K_per_s']:.1f} K s$^{{-1}}$".replace("-", "−"),
         COLORS["ink"], va="top")
    if np.isfinite(n["t_bd0"]):
        note(aa, 0.5 * (n["t_bd0"] + n["t_bd1"]), 0.98, "Beam\nloss", COLORS["ref"],
             transform=aa.get_xaxis_transform(), ha="center", va="top", linespacing=1.0)
    aa.set_ylabel("Temperature (K)")
    aa.set_title("Temperature through the window no reference refinement covers")
    aa.margins(y=0.08)
    panel_letter(aa, "a")

    # panel b: alpha fraction
    ab.plot(conv["t_s"], conv["ref_f_alpha"], "o", ms=2.0, mfc="white",
            mec=COLORS["ref"], mew=0.5, zorder=3)
    ab.plot(cens["t_s"], cens["ref_f_alpha"], "x", ms=3.2, mew=0.7,
            color=COLORS["ref"], zorder=3)
    ab.plot(t, fa, "-", color=COLORS["model"], lw=1.25, zorder=4)
    f_on = float(q.at[n["i_on"], "f_alpha"])
    ab.plot([n["t_on"], n["t_half"]], [f_on, 0.5], "o", ms=3.6,
            mfc=COLORS["model"], mec="white", mew=0.6, zorder=5)
    ab.annotate(f"Onset {n['T_on']:.0f} K,\n{n['dt_inc']:.1f} s after quench start",
                xy=(n["t_on"], f_on), xytext=(n["t_on"] - 0.7, 0.62),
                fontsize=SIZES["small"], ha="right", va="center", color=COLORS["ink"],
                arrowprops=dict(arrowstyle="-", lw=0.5, color=COLORS["ink"],
                                shrinkA=1, shrinkB=2.5))
    ab.annotate(f"$f_\\alpha$ = 0.5 at {n['T_half']:.0f} K,\n{n['dt_half']:.1f} s after onset",
                xy=(n["t_half"], 0.5), xytext=(n["t_half"] + 1.6, 0.30),
                fontsize=SIZES["small"], ha="left", va="center", color=COLORS["ink"],
                arrowprops=dict(arrowstyle="-", lw=0.5, color=COLORS["ink"],
                                shrinkA=1, shrinkB=2.5))
    ab.set_ylim(-0.04, 1.04)
    ab.yaxis.set_major_locator(FixedLocator([0, 0.25, 0.5, 0.75, 1.0]))
    ab.set_ylabel("$\\alpha$ fraction, $f_\\alpha$")
    ab.set_title(f"$\\alpha$ appears {n['dt_inc']:.1f} s after the quench starts")
    handles = [
        Line2D([], [], color=COLORS["model"], lw=1.25, label="Neuro-symbolic decoder, 0.16 s frames"),
        Line2D([], [], ls="", marker="o", ms=3, mfc="white", mec=COLORS["ref"], mew=0.6,
               label="Single-frame Rietveld"),
        Line2D([], [], ls="", marker="x", ms=3.5, mew=0.8, color=COLORS["ref"],
               label="Rietveld start-up artefact (excluded)"),
    ]
    ab.legend(handles=handles, loc="lower right", bbox_to_anchor=(1.0, 0.04))
    panel_letter(ab, "b")

    # panel c: V in beta
    i_on, i_h = n["i_on"], n["i_half"]
    ac.axvspan(n["t_on"], n["t_half"], color=COLORS["stage1_bg"], lw=0, zorder=0)
    ac.axvspan(n["t_half"], t.max(), color=COLORS["stage2_bg"], lw=0, zorder=0)
    ac.axhline(QUOTED["nominal_W_V"], color=COLORS["guide"], lw=0.7, ls=(0, (3, 2)), zorder=1)
    ac.plot(t[: i_on + 1], wv[: i_on + 1], "-", color=COLORS["beta_only"], lw=1.1, zorder=3)
    ac.plot(t[i_on: i_h + 1], wv[i_on: i_h + 1], "-", color=COLORS["stage1"], lw=1.4, zorder=4)
    ac.plot(t[i_h:], wv[i_h:], "-", color=COLORS["stage2"], lw=1.4, zorder=4)

    ytop = 0.97
    note(ac, 0.5 * (n["t_on"] + n["t_half"]), ytop, "Stage I", COLORS["stage1"],
         transform=ac.get_xaxis_transform(), ha="center", va="top", fontweight="bold")
    note(ac, n["t_half"] + 0.5, ytop, "Stage II", COLORS["stage2"],
         transform=ac.get_xaxis_transform(), ha="left", va="top", fontweight="bold")
    note(ac, 0.4, QUOTED["nominal_W_V"] + 0.006, "Alloy average", COLORS["ref"], va="bottom")
    note(ac, n["t_on"] - 0.3, 0.085,
         f"Partitionless:\n$W_V^\\beta$ = {n['wv1_lo']:.3f}–{n['wv1_hi']:.3f}",
         COLORS["stage1"], ha="right", va="center")
    note(ac, 24.5, 0.075,
         f"V partitions into $\\beta$:\n{n['wv2_0']:.3f} → {n['wv2_1']:.3f}"
         f" ({n['T2_0']:.0f} → {n['T2_1']:.0f} K)",
         COLORS["stage2"], va="center")
    ac.set_ylim(0.0, 0.215)
    ac.yaxis.set_major_locator(FixedLocator([0, 0.05, 0.10, 0.15, 0.20]))
    ac.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.2f}" if v else "0"))
    ac.set_ylabel("V in $\\beta$, $W_V^\\beta$")
    ac.set_title("V stays put while $\\alpha$ grows to half, then moves into $\\beta$")
    ac.set_xlabel("Time (s)")
    ac.set_xlim(-0.3, t.max() + 0.3)
    panel_letter(ac, "c")

    fig.align_ylabels([aa, ab, ac])
    return fig, n


def plot_v14_quench(df, out_dir, *, formats=DEFAULT_FORMATS, manuscript_figs=None):
    fig, n = build_v14_quench(df)
    print_v14_caption_numbers(n)
    return save_figure(fig, "fig_v14_quench", out_dir, formats, manuscript_figs)


def print_v14_caption_numbers(n):
    print("fig_v14_quench caption numbers")
    print(f"  pure-beta start T        {n['T_beta']:.1f} K")
    print(f"  onset                    t = {n['t_on']:.2f} s, {n['dt_inc']:.2f} s after quench start, T = {n['T_on']:.1f} K")
    print(f"  f_alpha = 0.50           t = {n['t_half']:.2f} s (+{n['dt_half']:.2f} s), T = {n['T_half']:.1f} K")
    print(f"  Rietveld MAE (converged) {n['mae']:.4f} over {n['n_conv']} frames")
    print(f"  beam loss                {n['t_bd0']:.2f}-{n['t_bd1']:.2f} s")
    print(f"  Stage I W_V (P10-P90)    {n['wv1_lo']:.4f}-{n['wv1_hi']:.4f}")
    print(f"  Stage II W_V             {n['wv2_0']:.4f} -> {n['wv2_1']:.4f} ({n['T2_0']:.0f} -> {n['T2_1']:.0f} K)")


# V3-2 three-cycle study
def _crossing_row(gp: pd.DataFrame, level: float):
    """First frame where fa_bic20 stays >= level for 3 consecutive frames."""
    hit = gp["fa_bic20"].rolling(3).min() >= level
    if not hit.any():
        return None
    return gp.loc[max(0, int(hit.idxmax()) - 2)]


def _time_s(frame: pd.DataFrame) -> np.ndarray:
    """Seconds on the experiment clock for each row. Uses `t_s` if present,
    otherwise `t_ks`; if all frames of a GE file share one time stamp, adds
    0.16 s per frame within the file."""
    if "t_s" in frame:
        return frame["t_s"].to_numpy(float)
    t = frame["t_ks"].to_numpy(float) * 1e3
    if "GE_filenumber" in frame and "Frame_number" in frame:
        g = frame.groupby("GE_filenumber")
        if (g["t_ks"].nunique() == 1).all():
            first = g["Frame_number"].transform("min")
            t = t + 0.16 * (frame["Frame_number"] - first).to_numpy(float)
    return t


def v32_numbers(df: pd.DataFrame) -> dict:
    sums = df[df["is_sum"].astype(bool) & df["good_beam"].astype(bool)]
    sums = sums.sort_values("GE_filenumber").reset_index(drop=True)
    f016 = df[df["is_016s"].astype(bool) & df["good_beam"].astype(bool)]
    cycles = {}
    for c, hold_s in ((1, 60.0), (2, 300.0), (3, 1800.0)):
        hold = sums[sums["hold_cycle"] == c]
        gp = (df[df["in_cooling_ramp"].astype(bool) & (df["cycle"] == c)]
              .sort_values(["GE_filenumber", "Frame_number"]).reset_index(drop=True))
        t_end_hold = float(hold["t_ks"].max()) * 1e3
        gp = gp.assign(t_cool_s=_time_s(gp) - t_end_hold)
        marks = {}
        for lv in CCT_FRACTIONS:
            r = _crossing_row(gp, lv)
            marks[lv] = None if r is None else dict(
                t=float(r["t_cool_s"]), T=float(r["T_K"]),
                T_pyro=float(r["T_pyro_K"]) if "T_pyro_K" in r else np.nan)
        cycles[c] = dict(hold_s=hold_s, gp=gp, marks=marks,
                         span=(float(hold["t_ks"].min()), float(hold["t_ks"].max())))
    return dict(sums=sums, cycles=cycles, n_total=int(len(df)),
                med_rwp=float(f016["rwp"].median()))


def build_v32_cycles(df: pd.DataFrame):
    apply_style()
    n = v32_numbers(df)
    sums, cyc = n["sums"], n["cycles"]
    hold_lbl = {1: "60 s", 2: "300 s", 3: "1.8 ks"}

    fig = plt.figure(figsize=(WIDTH_MM * MM, HEIGHT_MM["v32"] * MM))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.42, 1.0], height_ratios=[1.0, 0.72],
                          wspace=0.30, hspace=0.12,
                          left=0.075, right=0.975, top=0.90, bottom=0.135)
    a1 = fig.add_subplot(gs[0, 0])
    a2 = fig.add_subplot(gs[1, 0], sharex=a1)
    b = fig.add_subplot(gs[:, 1])

    # panel a: full history
    for c, d in cyc.items():
        lo, hi = d["span"]
        for ax in (a1, a2):
            ax.axvspan(lo, hi, color=COLORS["cycle"][c], alpha=0.15, lw=0, zorder=0)
        note(a1, 0.5 * (lo + hi), 1.0, hold_lbl[c], COLORS["cycle"][c],
             transform=a1.get_xaxis_transform(), ha="center", va="bottom",
             fontweight="bold")
    a1.plot(sums["t_ks"], sums["T_K"], "-", color=COLORS["ink"], lw=0.85, zorder=3)
    a2.plot(sums["t_ks"], sums["f_alpha"], "-", color=COLORS["ink"], lw=0.85, zorder=3)
    a1.set_ylabel("Temperature (K)")
    a1.yaxis.set_major_locator(FixedLocator([400, 800, 1200]))
    a1.set_ylim(250, 1420)
    a1.tick_params(labelbottom=False)
    a1.set_title("Three holds at 1323 K on one specimen, no reference labels", pad=12)
    a2.set_ylim(-0.06, 1.06)
    a2.yaxis.set_major_locator(FixedLocator([0, 0.5, 1]))
    a2.set_ylabel("$f_\\alpha$")
    a2.set_xlabel("Time (ks)")
    a2.set_xlim(0, float(sums["t_ks"].max()) * 1.005)
    fig.align_ylabels([a1, a2])
    panel_letter(a1, "a", y_pt=12.0)

    # panel b: CCT diagram
    tmin, tmax = np.inf, 0.0
    for c, d in cyc.items():
        gp = d["gp"]
        ok = gp["t_cool_s"] > 0
        tt, TT = gp.loc[ok, "t_cool_s"].to_numpy(), gp.loc[ok, "T_K"].to_numpy()
        order = np.argsort(tt)
        b.plot(tt[order], TT[order], "-", color=COLORS["cycle"][c], lw=1.0, alpha=0.9, zorder=2)
        tmin, tmax = min(tmin, tt.min()), max(tmax, tt.max())
        for lv, m in d["marks"].items():
            if m is None or m["t"] <= 0:
                continue
            filled = lv != CCT_FRACTIONS[0]
            b.plot(m["t"], m["T"], CCT_MARKERS[lv], ms=5.0 if lv != 0.50 else 4.6,
                   mfc=COLORS["cycle"][c] if filled else "white",
                   mec="white" if filled else COLORS["cycle"][c],
                   mew=0.6 if filled else 1.0, zorder=4 + c)

    t50 = {c: d["marks"][0.50]["T"] for c, d in cyc.items() if d["marks"][0.50]}
    d12 = t50[2] - t50[1] if {1, 2} <= t50.keys() else np.nan
    d23 = t50[3] - t50[2] if {2, 3} <= t50.keys() else np.nan
    note(b, 0.04, 0.36,
         f"Shift in $T_{{0.50}}$\n60 s → 300 s: {d12:+.1f} K\n"
         f"300 s → 1.8 ks: {d23:+.1f} K".replace("-", "−"),
         COLORS["ink"], transform=b.transAxes, ha="left", va="bottom", linespacing=1.3)

    b.set_xscale("log")
    b.set_xlim(max(tmin * 0.7, 0.5), tmax * 2.4)
    b.xaxis.set_major_locator(FixedLocator([1, 2, 5, 10, 20, 50, 100, 200, 500]))
    b.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    b.xaxis.set_minor_formatter(NullFormatter())
    b.set_xlabel("Time since end of 1323 K hold (s)")
    b.set_ylabel("Temperature (K)")
    b.margins(y=0.05)
    b.set_title("Longer holds lower the $\\alpha$ start, saturating by 300 s", pad=12)

    key = [Line2D([], [], ls="", marker=CCT_MARKERS[lv], ms=4.2,
                  mfc="white" if lv == CCT_FRACTIONS[0] else COLORS["ink"],
                  mec=COLORS["ink"], mew=0.9,
                  label=f"$f_\\alpha$ = {lv:.2f}" + (" (start)" if lv == CCT_FRACTIONS[0] else ""))
           for lv in CCT_FRACTIONS]
    paths_ = [Line2D([], [], color=COLORS["cycle"][c], lw=1.6, label=f"{hold_lbl[c]} hold")
              for c in cyc]
    b.legend(handles=paths_ + key, loc="lower left", ncol=2, columnspacing=1.0,
             handletextpad=0.4)
    panel_letter(b, "b", y_pt=12.0)
    return fig, n


def plot_v32_cycles(df, out_dir, *, formats=DEFAULT_FORMATS, manuscript_figs=None):
    fig, n = build_v32_cycles(df)
    print_v32_caption_numbers(n)
    return save_figure(fig, "fig_v32_cycles", out_dir, formats, manuscript_figs)


def print_v32_caption_numbers(n):
    print("fig_v32_cycles caption numbers")
    print(f"  patterns {n['n_total']:,}; median Rwp of good-beam 0.16 s frames {n['med_rwp']:.3f}")
    rows = []
    for c, d in n["cycles"].items():
        for lv, m in d["marks"].items():
            if m:
                rows.append((c, d["hold_s"], lv, m["t"], m["T"], m["T_pyro"]))
    tab = pd.DataFrame(rows, columns=["cycle", "hold_s", "f_alpha", "t_since_hold_s", "T_xrd_K", "T_pyro_K"])
    tab["f_alpha"] = tab["f_alpha"].map("{:.2f}".format)
    print(tab.to_string(index=False, float_format=lambda v: f"{v:.1f}"))


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="Render fig_v14_quench and fig_v32_cycles.")
    ap.add_argument("--only", choices=("v14", "v32"))
    ap.add_argument("--data-dir", type=Path, default=getattr(paths, "BEYOND_REF", None))
    ap.add_argument("--out-dir", type=Path,
                    default=(paths.RESULTS / "figures") if paths else Path("figures"))
    ap.add_argument("--manuscript-figs", type=Path, default=None,
                    help="Optional directory for synced figure PDFs (default: disabled).")
    ap.add_argument("--no-sync-manuscript", action="store_true")
    ap.add_argument("--formats", nargs="+", default=list(DEFAULT_FORMATS))
    return ap.parse_args(argv)


def main(argv=None) -> int:
    a = parse_args(argv)
    if a.data_dir is None:
        raise SystemExit("Give --data-dir (paths.py not found).")
    ms = None if a.no_sync_manuscript else a.manuscript_figs
    fm = tuple(a.formats)
    jobs = {"v14": ("v14_afap_016s_results.csv", plot_v14_quench),
            "v32": ("v32_cycles_results.csv", plot_v32_cycles)}
    for key, (csv, fn) in jobs.items():
        if a.only not in (None, key):
            continue
        p = a.data_dir / csv
        if not p.exists():
            raise FileNotFoundError(f"Missing {p}. Run src/analyze_beyond_reference.py first.")
        out = fn(pd.read_csv(p), a.out_dir, formats=fm, manuscript_figs=ms)
        print(f"{key} -> " + ", ".join(str(x) for x in out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())