#!/usr/bin/env python3
"""
make_figures.py

Figures and source-data tables for the 2-theta pipeline (written to results/figures/):

    graphical_abstract     overview schematic (Steps 1-4)
    fig1_architecture      encoder-decoder architecture schematic
    fig_test_fit           simulated test set R_wp distribution and median fit
    fig2_decomposition     physics gap vs. parameter gap and parameter errors
    fig4_adaptation        label-free adaptation summary per run and quantity
    fig4b_trajectories     adapted AM vs. held-out wrought trajectories
    fig5_refinement_starts Rietveld initialization from CIFs vs. encoder
    fig6_fits              experimental diffractogram fits before/after adaptation
"""
from __future__ import annotations

import argparse, glob, math, re, shutil, warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Polygon, Circle, Rectangle, FancyArrowPatch
from matplotlib.gridspec import GridSpecFromSubplotSpec

import paths

warnings.filterwarnings('ignore', category=RuntimeWarning)
R = paths.RESULTS
ap = argparse.ArgumentParser(description='paper figures (unified style & SI units)')
ap.add_argument('--latents', default=str(paths.REAL_LATENTS))
ap.add_argument('--npz', default=str(paths.REAL_NPZ))
ap.add_argument('--comparison', default=str(paths.COMPARISON_SIM),
                help='compare_with_rietveld.py output for the simulation-trained encoder')
ap.add_argument('--predictions-adapted', default=str(paths.ADAPTED_PREDICTIONS),
                help='adapt_vw.py --fix rietveld: the adapted encoder on every frame')
ap.add_argument('--comparison-adapted', default=str(paths.COMPARISON_ADAPTED),
                help='compare_with_rietveld.py output for the adapted encoder')
ap.add_argument('--init-dir', default=str(R / 'init_test'))
ap.add_argument('--ckpt', default=None, help='default: newest checkpoint of xrd_encoder_decoder_2theta')
ap.add_argument('--adapted', default=str(paths.ADAPT_VW / 'adapt_vw_fixrietveld_pure.pt'))
ap.add_argument('--cache', default=str(paths.CACHE))
ap.add_argument('--reuse-test', action='store_true', help='fig_test_fit: redraw from the saved test CSV')
ap.add_argument('--window', type=float, nargs=2, default=(3.0, 11.05))
ap.add_argument('--fit-am', type=int, default=None, help='fig6a frame (row of the real table)')
ap.add_argument('--fit-heldout', type=int, default=None, help='fig6b frame')
ap.add_argument('--traj-am', default='V5-5_insitu',
                help='fig4b panel a: unlabeled AM run included in adaptation (default: V5-5_insitu = AM run 5)')
ap.add_argument('--traj-run', default=None,
                help='fig4b panel b: unseen wrought run code (default: wrought run with most frames)')
ap.add_argument('--boot', type=int, default=2000)
ap.add_argument('--block', type=int, default=20)
ap.add_argument('--out', default=str(R / 'figures'))
ap.add_argument('--manuscript-figs', default=None,
                help='optional directory for synced figure PDFs (default: disabled)')
ap.add_argument('--only', nargs='*', default=None)
ap.add_argument('--formats', nargs='*', default=['pdf', 'svg', 'png', 'tiff'])
ap.add_argument('--debug', action='store_true', help='stop on the first error')
a = ap.parse_args()

OUT = Path(a.out)
(OUT / 'source_data').mkdir(parents=True, exist_ok=True)
MS_FIGS = Path(a.manuscript_figs) if a.manuscript_figs else None
NOTES: list[str] = []
RNG = np.random.default_rng(0)
MIN_SEQ_FRAMES = 20
LAM = 0.1839
K_OFFSET = 273.15
WIN = f'_{int(a.window[0])}to{int(round(a.window[1]))}deg'

# Optional mapping from results/figures/<name>.pdf -> <ms_name>.pdf when --manuscript-figs is set
MS_MAP = {
    'graphical_abstract': 'graphical_abstract.pdf',
    'fig1_architecture': 'fig1_architecture.pdf',
    'fig_test_fit': 'fig2_test_fit.pdf',
    'fig2_decomposition': 'fig3_decomposition.pdf',
    'fig4b_trajectories': 'fig4_trajectories.pdf',
    'fig5_refinement_starts': 'fig5_refinement.pdf',
    'fig6_fits': 'fig6_fits.pdf',
}

# typography and palette
MM = 1 / 25.4
W2 = 188 * MM
mpl.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['DejaVu Sans', 'Arial', 'Helvetica', 'Liberation Sans'],
    'svg.fonttype': 'none',
    'pdf.fonttype': 42,
    'ps.fonttype': 42,
    'font.size': 8.0,
    'axes.labelsize': 8.5,
    'axes.titlesize': 8.8,
    'xtick.labelsize': 7.8,
    'ytick.labelsize': 7.8,
    'legend.fontsize': 7.8,
    'axes.linewidth': 0.65,
    'xtick.major.width': 0.65,
    'ytick.major.width': 0.65,
    'xtick.major.size': 2.8,
    'ytick.major.size': 2.8,
    'axes.spines.right': False,
    'axes.spines.top': False,
    'legend.frameon': False,
    'lines.linewidth': 1.1,
    'axes.titlepad': 5.0,
    'axes.labelpad': 3.5,
    'mathtext.default': 'regular',
})

C = {
    'ref': '#1F2933',       # reference refinement / observed intensities
    'sim': '#3C5488',       # encoder before adaptation / encoder start
    'adapt': '#E64B35',     # encoder after adaptation
    'true_syn': '#E64B35',  # true synthetic parameters
    'true': '#00A087',      # fixed GSAS-II decoder
    'cif': '#6E7781',       # CIF starts / noise floor
    'grey': '#6E7781',
    'light': '#D5DAE0',
    'sim_fill': '#C7D3E8',
    'adapt_fill': '#FAD2CC',
    'up': '#C62828',
    'down': '#00A087',
    'steel': '#5C6773',     # gamma-Fe (316L)
    'alpha': '#3C5488',     # alpha-Ti64
    'beta': '#843C78',      # beta-Ti64
    'w1': '#3C5488',
    'w2': '#00A087',
}
PH = ('steel', 'alpha', 'beta')
PH_LBL = {'steel': 'γ-Fe', 'alpha': 'α-Ti64', 'beta': 'β-Ti64'}
PH_FULL = {'steel': 'γ-Fe (316L)', 'alpha': 'α-Ti64', 'beta': 'β-Ti64'}
TTH_LBL = '2θ (°)'
RWP_SYM = '$R_{\\mathrm{wp}}$'

# Cell masses of the CIFs (GSAS-II weight fraction = scale x cell mass, normalized)
_M = dict(Fe=55.845, Ti=47.867, V=50.9415, Al=26.9815)
CELL_MASS = np.array([
    4 * _M['Fe'],
    2 * (0.9 * _M['Ti'] + 0.04 * _M['V'] + 0.06 * _M['Al']),
    2 * (0.25 * _M['Al'] + 0.25 * _M['Ti'] + 0.5 * _M['V']),
])


def to_weight(scale_fractions):
    w = np.asarray(scale_fractions, float) * CELL_MASS
    return w / w.sum(-1, keepdims=True)


def panel(ax, letter, dx=-28, dy=6):
    lbl = letter if letter.startswith('(') else f'({letter})'
    ax.annotate(lbl, xy=(0, 1), xycoords='axes fraction', xytext=(dx, dy),
                textcoords='offset points', fontsize=10.0, fontweight='bold',
                color='#111111', ha='left', va='bottom', annotation_clip=False)


def save(fig, name, pad_inches=0.06):
    for fmt in a.formats:
        kw = dict(bbox_inches='tight', pad_inches=pad_inches, facecolor='white')
        if fmt in ('tiff', 'tif'):
            kw.update(dpi=600, pil_kwargs={'compression': 'tiff_lzw'})
        elif fmt == 'png':
            kw.update(dpi=300)
        fig.savefig(OUT / f'{name}.{fmt}', **kw)
    if MS_FIGS is not None and name in MS_MAP and 'pdf' in a.formats:
        MS_FIGS.mkdir(parents=True, exist_ok=True)
        shutil.copy2(OUT / f'{name}.pdf', MS_FIGS / MS_MAP[name])
        print(f'  synced -> {MS_FIGS / MS_MAP[name]}')
    plt.close(fig)
    print(f'  wrote {OUT}/{name}.{{{",".join(a.formats)}}}')


def source(df, name):
    df.to_csv(OUT / 'source_data' / f'{name}.csv', index=False)


def natural_key(s):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r'(\d+)', str(s))]


def read_reffit(path):
    import compare_with_rietveld as rf
    D = rf.rename_columns(pd.read_csv(path))
    D = D[~D['rietveld_row_is_a_single_frame_not_the_summed_image'].astype(bool)]
    return D.set_index('row')


def bragg_2theta(row_like):
    cub = [(1, 1, 1), (2, 0, 0), (2, 2, 0), (3, 1, 1), (2, 2, 2), (4, 0, 0), (3, 3, 1), (4, 2, 0)]
    bcc = [(1, 1, 0), (2, 0, 0), (2, 1, 1), (2, 2, 0), (3, 1, 0), (2, 2, 2), (3, 2, 1)]
    hcp = [(1, 0, 0), (0, 0, 2), (1, 0, 1), (1, 0, 2), (1, 1, 0), (1, 0, 3), (2, 0, 0), (1, 1, 2),
           (2, 0, 1), (0, 0, 4), (2, 0, 2), (1, 0, 4), (2, 0, 3), (2, 1, 0), (2, 1, 1)]
    tt = lambda inv_d: np.degrees(2 * np.arcsin(np.clip(LAM * inv_d / 2, -1, 1)))
    r = row_like
    return {
        'steel': [tt(math.sqrt(h * h + k * k + l * l) / r['steel_a']) for h, k, l in cub],
        'alpha': [tt(math.sqrt(4 * (h * h + h * k + k * k) / (3 * r['alpha_a'] ** 2) + l * l / r['alpha_c'] ** 2))
                  for h, k, l in hcp],
        'beta': [tt(math.sqrt(h * h + k * k + l * l) / r['beta_a']) for h, k, l in bcc],
    }


def held_runs(v, run=5, tol=1e-10):
    v = np.asarray(v, float)
    same = np.r_[False, np.abs(np.diff(v)) <= tol]
    out, i = np.zeros(len(v), bool), 0
    while i < len(v):
        j = i
        while j + 1 < len(v) and same[j + 1]:
            j += 1
        if j - i + 1 >= run:
            out[i:j + 1] = True
        i = j + 1
    return out


# real-frame table and run labels
DF = pd.read_csv(a.latents, low_memory=False) if Path(a.latents).exists() else None
LABEL = {}
if DF is not None:
    DF['group'] = DF['group'].astype(str).str.upper()
    _n = DF.groupby('folder').size()
    for grp, stem in (('V', 'AM run'), ('W', 'Wrought run')):
        shown = [f for f in DF.loc[DF.group == grp, 'folder'].unique() if _n[f] >= MIN_SEQ_FRAMES]
        for i, f in enumerate(sorted(shown, key=natural_key), 1):
            LABEL[f] = f'{stem} {i}'
    codes = sorted(DF.folder.unique(), key=natural_key)
    pd.DataFrame({
        'sequence': codes,
        'label': [LABEL.get(f, f'not shown (< {MIN_SEQ_FRAMES} frames)') for f in codes],
        'frames': [int(_n[f]) for f in codes],
    }).to_csv(OUT / 'figure_labels.csv', index=False)
    DF['ref__steel_a'], DF['ref__alpha_a'], DF['ref__alpha_c'], DF['ref__beta_a'] = DF.a_0, DF.a_1, DF.c_1, DF.a_2
    for k, p in enumerate(PH):
        DF[f'ref__wt_{p}'] = DF[f'WgtFrac_{k}']
    DF['ref__f_alpha'] = DF.WgtFrac_1 / (DF.WgtFrac_1 + DF.WgtFrac_2)
    DF['held_beta'] = False
    for f, g in DF.groupby('folder'):
        g = g.sort_values('GE_filenumber')
        DF.loc[g.index, 'held_beta'] = held_runs(g['a_2']) | np.isclose(g['a_2'], 3.19)


def seq_label(f):
    return LABEL.get(f, str(f))


def predictions(latents_csv):
    P = pd.read_csv(latents_csv, low_memory=False)
    assert len(P) == len(DF) and (P.GE_filenumber.values == DF.sort_index().GE_filenumber.values).all(), \
        f'{latents_csv} is not row-aligned with {a.latents}'
    out = pd.DataFrame(index=P.index)
    for k, src in (('steel_a', 'steel__lat_a'), ('alpha_a', 'alpha__lat_a'),
                   ('alpha_c', 'alpha__lat_c'), ('beta_a', 'beta__lat_a')):
        out[k] = P[f'pred__{src}']
    w = to_weight(P[['pred__frac_steel', 'pred__frac_alpha', 'pred__frac_beta']].to_numpy())
    for k, p in enumerate(PH):
        out[f'wt_{p}'] = w[:, k]
    out['f_alpha'] = w[:, 1] / (w[:, 1] + w[:, 2])
    return out


def temperature_kelvin(a_steel, a0, T0_C=22.0):
    """Specimen temperature (K) from steel lattice parameter (Whitney et al. 2025, Eq. 2)."""
    e = (a_steel - a0) / a0
    t_c = T0_C + 63032 * e - 1003300 * e ** 2 + 20171000 * e ** 3
    return t_c + K_OFFSET


QTY = [
    ('steel_a', 'γ-Fe $a$', None, False),
    ('alpha_a', 'α-Ti64 $a$', 'WgtFrac_1', False),
    ('alpha_c', 'α-Ti64 $c$', 'WgtFrac_1', False),
    ('beta_a', 'β-Ti64 $a$', 'WgtFrac_2', True),
    ('f_alpha', 'α-Ti64 wt. frac. (Ti)', None, False),
    ('wt_steel', 'γ-Fe wt. frac.', None, False),
    ('wt_alpha', 'α-Ti64 wt. frac.', None, False),
    ('wt_beta', 'β-Ti64 wt. frac.', None, False),
]
N_LATTICE = 4


def find_ckpt():
    if a.ckpt:
        return a.ckpt
    c = paths.latest_checkpoint('xrd_encoder_decoder_2theta')
    if c is None:
        raise FileNotFoundError('no checkpoint: pass --ckpt')
    return str(c)


# fig1_architecture: encoder-decoder schematic (panels a-d)
def fig1_architecture():
    import torch
    from xrd_model import LitXRDEncoder
    from xrd_data import XRDDataModule
    from bkg_fit import cheb_basis_2theta, fit_scale_bkg, peaks_only

    d = np.load(a.npz)
    tth = d['tth']
    # Representative three-phase experimental diffractogram (gamma-Fe + alpha-Ti64 + beta-Ti64)
    idx = 7069 if len(d['I']) > 7069 else 0
    yobs_raw = d['I'][idx].astype(float)

    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    dm = XRDDataModule(a.cache, batch_size=128, num_workers=0, noise=False)
    dm.setup()
    model = LitXRDEncoder.load_from_checkpoint(
        find_ckpt(), map_location=dev, tth_grid=dm.tth, scalar_mu=dm.mu,
        scalar_sd=dm.sd, recon_weight=0.5, strict=False
    ).to(dev).eval()
    fm = model.forward_model
    basis = cheb_basis_2theta(fm.two_theta).to(dev)
    with torch.no_grad():
        x = torch.tensor(yobs_raw, dtype=torch.float32, device=dev).view(1, 1, -1)
        yo = x.squeeze(1).double()
        sig = torch.tensor(d['sigma'][idx], dtype=torch.float64, device=dev).clamp(min=1e-12).unsqueeze(0)
        w = 1.0 / (sig ** 2)
        p_sc, logits = model(x, None)
        lat = model.to_latent_dict(p_sc, logits)
        pk = peaks_only(fm, lat)
        yp, theta = fit_scale_bkg(pk, yo, w, basis)
        # theta has [scale, c0..c6] -> background = theta[:, 1:] @ basis.T
        bkg = (theta[:, 1:] @ basis.T)[0].cpu().numpy()
        ycalc = yp[0].cpu().numpy()

    ymax = float(yobs_raw.max())
    yobs = yobs_raw / ymax
    ycalc = ycalc / ymax
    bkg = bkg / ymax

    fig = plt.figure(figsize=(W2 * 1.04, 118 * MM))
    ax_a = fig.add_axes([0.065, 0.56, 0.250, 0.35])
    ax_bc = fig.add_axes([0.330, 0.45, 0.662, 0.51])
    ax_bc.set_xlim(0, 1)
    ax_bc.set_ylim(0, 1)
    ax_bc.axis('off')
    ax_d = fig.add_axes([0.065, 0.08, 0.800, 0.34])

    # panel (a): input diffractogram
    ax_a.plot(tth, yobs, color=C['ref'], lw=0.85)
    ax_a.set_xlim(tth[0], tth[-1])
    ax_a.set_ylim(-0.02, 1.08)
    ax_a.set_yticks([0.0, 0.5, 1.0])
    ax_a.set_xticks([4, 6, 8, 10, 12])
    ax_a.set_xlabel(TTH_LBL)
    ax_a.set_ylabel('Intensity (normalized)')
    ax_a.text(0.0, 1.07, '(a)', transform=ax_a.transAxes, fontsize=10, fontweight='bold', va='bottom', ha='left')
    ax_a.text(0.15, 1.07, 'Input diffractogram', transform=ax_a.transAxes, fontsize=9, fontweight='bold',
              va='bottom', ha='left', color='#111111')

    # Zoomed Bragg-peak inset showing individual bins
    ins = ax_a.inset_axes([0.55, 0.52, 0.41, 0.41])
    m_ins = (tth >= 4.92) & (tth <= 5.08)
    ins.plot(tth[m_ins], yobs[m_ins], '-o', color=C['ref'], lw=0.7, ms=1.6, mew=0)
    ins.set_xticks([])
    ins.set_yticks([])
    for sp in ('top', 'right', 'bottom', 'left'):
        ins.spines[sp].set_visible(True)
        ins.spines[sp].set_color('#888888')
        ins.spines[sp].set_linewidth(0.6)
    ax_a.text(0.755, 0.48, '2,000 bins,\n0.005° step', transform=ax_a.transAxes,
              ha='center', va='top', fontsize=7.5, color='#555555', linespacing=1.15)

    # panel (b): 1D ConvNeXt encoder
    ax_bc.text(0.025, 0.92, '(b)', fontsize=10, fontweight='bold', va='bottom', ha='left', color='#111111')
    ax_bc.text(0.090, 0.92, 'Encoder', fontsize=9, fontweight='bold', va='bottom', ha='left', color='#111111')

    ax_bc.annotate('', xy=(0.058, 0.62), xytext=(-0.015, 0.62),
                   arrowprops=dict(arrowstyle='-|>', color=C['ref'], lw=1.1, mutation_scale=10),
                   annotation_clip=False)

    stages = [
        (0.068, 0.49, 0.056, 0.25),
        (0.154, 0.46, 0.045, 0.31),
        (0.228, 0.43, 0.036, 0.37),
        (0.290, 0.40, 0.026, 0.43),
    ]
    for idx_s, (sx, sy, sw, sh) in enumerate(stages):
        for k in (2, 1, 0):
            dx_k, dy_k = k * 0.0065, k * 0.014
            fc = C['sim_fill'] if k == 0 else '#DCEBF7'
            ax_bc.add_patch(Rectangle((sx + dx_k, sy + dy_k), sw, sh,
                                      facecolor=fc, edgecolor=C['sim'], lw=0.85, zorder=5 - k))
        if idx_s < len(stages) - 1:
            nx = stages[idx_s + 1][0]
            ax_bc.annotate('', xy=(nx - 0.003, 0.62), xytext=(sx + sw + 0.015, 0.62),
                           arrowprops=dict(arrowstyle='-|>', color=C['ref'], lw=0.85, mutation_scale=8))

    ax_bc.text(0.205, 0.32, '1D ConvNeXt', ha='center', va='top', fontsize=8.4, fontweight='bold', color='#111111')
    ax_bc.text(0.205, 0.24, 'Features along 2θ', ha='center', va='top', fontsize=7.6, color='#555555')

    ax_bc.annotate('', xy=(0.360, 0.62), xytext=(0.332, 0.62),
                   arrowprops=dict(arrowstyle='-|>', color=C['ref'], lw=0.9, mutation_scale=8))

    tok_x0, tok_y0, tok_h, tok_w, tok_gap = 0.366, 0.46, 0.32, 0.0068, 0.0026
    for t_i in range(16):
        tx = tok_x0 + t_i * (tok_w + tok_gap)
        ax_bc.add_patch(Rectangle((tx, tok_y0), tok_w, tok_h, facecolor=C['sim'], edgecolor='none', zorder=4))
    ax_bc.text(tok_x0 + tok_w / 2, tok_y0 + tok_h + 0.025, '1', ha='center', va='bottom', fontsize=7.5, color='#555555')
    ax_bc.text(tok_x0 + 15 * (tok_w + tok_gap) + tok_w / 2, tok_y0 + tok_h + 0.025, '16',
               ha='center', va='bottom', fontsize=7.5, color='#555555')
    tok_mid = tok_x0 + 8 * (tok_w + tok_gap)
    ax_bc.text(tok_mid, 0.32, '16 tokens', ha='center', va='top', fontsize=8.4, fontweight='bold', color='#111111')
    ax_bc.text(tok_mid, 0.24, 'Pooled over 16 equal\n2θ segments', ha='center', va='top',
               fontsize=7.6, color='#555555', linespacing=1.15)

    tok_end = tok_x0 + 16 * (tok_w + tok_gap)
    ax_bc.annotate('', xy=(0.542, 0.62), xytext=(tok_end + 0.004, 0.62),
                   arrowprops=dict(arrowstyle='-|>', color=C['ref'], lw=0.9, mutation_scale=8))
    ax_bc.add_patch(FancyBboxPatch((0.548, 0.50), 0.078, 0.24, boxstyle='round,pad=0.012,rounding_size=0.02',
                                   facecolor='#F5F9FC', edgecolor=C['sim'], lw=1.1, zorder=4))
    ax_bc.text(0.587, 0.62, 'MLP\nhead', ha='center', va='center', fontsize=8.4, fontweight='bold',
               color='#111111', zorder=6)

    ax_bc.annotate('', xy=(0.668, 0.62), xytext=(0.640, 0.62),
                   arrowprops=dict(arrowstyle='-|>', color=C['ref'], lw=1.0, mutation_scale=9))

    # panel (c): predicted parameters (27 scalars + 3 phase fractions)
    ax_bc.text(0.675, 0.92, '(c)', fontsize=10, fontweight='bold', va='bottom', ha='left', color='#111111')
    ax_bc.text(0.738, 0.92, 'Predicted parameters', fontsize=9, fontweight='bold', va='bottom', ha='left', color='#111111')

    phase_rows = [
        ('Lattice ($a, c$)', '×4'),
        ('Crystallite size ($d$)', '×3'),
        ('Microstrain ($\\epsilon$)', '×3'),
        ('Debye–Waller ($B_{\\mathrm{iso}}$)', '×3'),
        ('Texture ($C_{\\ell m}$)', '×6'),
        ('Phase fractions ($f$)', '×3'),
    ]
    y_top = 0.83
    dy_row = 0.082
    sq_w, sq_h = 0.014, 0.032
    for i_r, (rname, rcnt) in enumerate(phase_rows):
        ry = y_top - i_r * dy_row
        ax_bc.text(0.676, ry, rname, ha='left', va='center', fontsize=7.6, color='#111111')
        for ip, ph_k in enumerate(('steel', 'alpha', 'beta')):
            sx = 0.902 + ip * 0.018
            ax_bc.add_patch(Rectangle((sx, ry - sq_h / 2), sq_w, sq_h, facecolor=C[ph_k], edgecolor='none'))
        ax_bc.text(0.998, ry, rcnt, ha='right', va='center', fontsize=7.4, color='#555555')

    y_div = y_top - len(phase_rows) * dy_row + 0.036
    ax_bc.plot([0.676, 0.998], [y_div, y_div], color=C['light'], lw=0.7)

    global_rows = [
        ('Zero shift ($z$)', 'global ×1'),
        ('Background ($b$)', 'global ×7'),
    ]
    for i_g, (gname, gcnt) in enumerate(global_rows):
        ry = y_div - 0.045 - i_g * dy_row
        ax_bc.text(0.676, ry, gname, ha='left', va='center', fontsize=7.6, color='#111111')
        ax_bc.text(0.998, ry, gcnt, ha='right', va='center', fontsize=7.4, color='#555555')

    y_leg = y_div - 0.045 - 2 * dy_row - 0.028
    leg_items = [('alpha', 'α-Ti64', 0.676), ('beta', 'β-Ti64', 0.778), ('steel', 'γ-Fe (316L)', 0.878)]
    for pk, plbl, lx in leg_items:
        ax_bc.add_patch(Rectangle((lx, y_leg - sq_h / 2), sq_w, sq_h, facecolor=C[pk], edgecolor='none'))
        ax_bc.text(lx + 0.018, y_leg, plbl, ha='left', va='center', fontsize=7.3, color='#222222')

    # panel (d): decoder reconstruction
    ax_d.plot(tth, yobs, 'o', ms=1.3, mew=0, color=C['ref'], label='Input (experimental)', zorder=2)
    ax_d.plot(tth, ycalc, color=C['sim'], lw=1.0, label='Reconstruction (decoder)', zorder=3)
    ax_d.plot(tth, bkg, color=C['cif'], lw=0.85, ls=(0, (4, 2)), label='Background', zorder=1)
    ax_d.set_xlim(tth[0], tth[-1])
    ax_d.set_ylim(-0.03, 1.14)
    ax_d.set_yticks([0.0, 0.5, 1.0])
    ax_d.set_xticks([4, 6, 8, 10, 12])
    ax_d.set_xlabel(TTH_LBL)
    ax_d.set_ylabel('Intensity (normalized)')
    ax_d.legend(loc='upper right', bbox_to_anchor=(0.76, 0.98), markerscale=2.2, handlelength=1.8)
    ax_d.text(0.0, 1.06, '(d)', transform=ax_d.transAxes, fontsize=10, fontweight='bold', va='bottom', ha='left')
    ax_d.text(0.048, 1.06, 'Reconstruction', transform=ax_d.transAxes, fontsize=9, fontweight='bold',
              va='bottom', ha='left', color='#111111')

    # decoder and reconstruction-loss feedback arrows
    over = fig.add_axes([0, 0, 1, 1], facecolor='none')
    over.set_xlim(0, 1)
    over.set_ylim(0, 1)
    over.axis('off')

    over.plot([0.945, 0.945, 0.880], [0.46, 0.25, 0.25], color=C['true'], lw=1.4, solid_capstyle='round')
    over.annotate('', xy=(0.875, 0.25), xytext=(0.895, 0.25),
                  arrowprops=dict(arrowstyle='-|>', color=C['true'], lw=1.4, mutation_scale=11))
    over.text(0.932, 0.385, 'Decoder', ha='right', va='bottom', fontsize=9, fontweight='bold', color=C['true'])
    over.text(0.932, 0.365, 'Differentiable\nGSAS-II physics', ha='right', va='top', fontsize=7.6,
              color='#444444', linespacing=1.15)

    over.plot([0.390, 0.390], [0.425, 0.460], color=C['sim'], lw=1.2, ls=(0, (4, 2.5)))
    over.add_patch(FancyBboxPatch((0.292, 0.462), 0.196, 0.046, boxstyle='round,pad=0.006,rounding_size=0.012',
                                  facecolor='#F5F9FC', edgecolor=C['sim'], lw=1.1, zorder=6))
    over.text(0.390, 0.485, f'Reconstruction loss ({RWP_SYM})', ha='center', va='center',
              fontsize=7.8, fontweight='bold', color=C['sim'], zorder=7)
    over.annotate('', xy=(0.390, 0.690), xytext=(0.390, 0.512),
                  arrowprops=dict(arrowstyle='-|>', color=C['sim'], lw=1.2, ls=(0, (4, 2.5)), mutation_scale=10))

    save(fig, 'fig1_architecture')


# graphical_abstract: 4-step workflow schematic
def graphical_abstract():
    from PIL import Image

    fig = plt.figure(figsize=(W2 * 1.42, 162 * MM))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 104)
    ax.set_ylim(0, 64)
    ax.axis('off')

    def step_badge(x, y, num, title, subtitle, col):
        ax.add_patch(Circle((x, y), 1.15, facecolor=col, edgecolor='none', zorder=5))
        ax.text(x, y, str(num), ha='center', va='center', fontsize=8.5, fontweight='bold', color='white', zorder=6)
        ax.text(x + 1.65, y, title, ha='left', va='center', fontsize=8.8, fontweight='bold', color=col)
        if subtitle:
            ax.text(x + 1.65, y - 1.65, subtitle, ha='left', va='top', fontsize=7.5, color='#444444', linespacing=1.2)

    # (1) train on simulation
    step_badge(19.0, 61.5, 1, 'TRAIN ON SIMULATION', None, C['sim'])
    ax.text(41.2, 61.5, 'Supervised parameter loss + reconstruction loss', ha='left', va='center',
            fontsize=7.8, color='#444444')

    xg = np.linspace(0, 1, 260)
    peaks_def = [
        [(0.18, 0.9, 0.010), (0.28, 0.65, 0.011), (0.35, 1.0, 0.010), (0.56, 0.50, 0.012), (0.76, 0.38, 0.014)],
        [(0.16, 0.5, 0.014), (0.31, 0.95, 0.013), (0.48, 0.45, 0.015), (0.68, 0.55, 0.015), (0.85, 0.28, 0.016)],
        [(0.20, 0.7, 0.009), (0.26, 0.85, 0.009), (0.37, 0.60, 0.010), (0.61, 0.42, 0.011), (0.80, 0.32, 0.012)],
    ]
    for k_p, pks in enumerate(peaks_def):
        yp = np.full_like(xg, 0.05)
        for mu_p, amp_p, w_p in pks:
            yp += amp_p * np.exp(-0.5 * ((xg - mu_p) / w_p) ** 2)
        ox = 19.5 + k_p * 0.7
        oy = 52.6 + k_p * 1.45
        al = 1.0 - 0.28 * k_p
        ax.plot(ox + xg * 13.5, oy + yp * 3.1, color=C['sim'], lw=0.95, alpha=al, zorder=4 - k_p)
    ax.text(27.0, 50.8, 'Simulated patterns', ha='center', va='top', fontsize=8.2, fontweight='bold', color='#111111')
    ax.text(27.0, 49.1, 'GSAS-II (50,000)', ha='center', va='top', fontsize=7.5, color='#555555')

    ax.plot([35.6, 39.2], [55.0, 55.0], color=C['sim'], lw=0.9, ls=(0, (3, 2)))
    ax.text(37.4, 55.6, 'Paired', ha='center', va='bottom', fontsize=7.2, color=C['sim'])

    # causal KG node sketch
    nodes = {
        'pat': (44.0, 56.8, False),
        'ref': (48.8, 58.6, False),
        'dev': (53.6, 56.4, False),
        'str': (50.4, 53.0, True),
        'mic': (44.8, 52.4, True),
    }
    edges = [('pat', 'ref'), ('ref', 'dev'), ('dev', 'str'), ('str', 'mic')]
    for u, v in edges:
        ax.plot([nodes[u][0], nodes[v][0]], [nodes[u][1], nodes[v][1]], color='#5C768D', lw=1.0, zorder=3)
    for nk, (nx, ny, filled) in nodes.items():
        ax.add_patch(Circle((nx, ny), 0.52, facecolor=C['sim'] if filled else 'white',
                            edgecolor=C['sim'], lw=1.2, zorder=4))
    ax.text(43.2, 56.8, 'Pattern', ha='right', va='center', fontsize=7.2, color='#333333')
    ax.text(48.8, 59.4, 'Reflection', ha='center', va='bottom', fontsize=7.2, color='#333333')
    ax.text(54.4, 56.4, 'PeakDeviation', ha='left', va='center', fontsize=7.2, color='#333333')
    ax.text(51.2, 52.7, 'StrainBroadening', ha='left', va='top', fontsize=7.2, color='#333333')
    ax.text(44.0, 52.4, 'Microstrain', ha='right', va='center', fontsize=7.2, color='#333333')
    ax.text(49.2, 50.8, 'Causal ontology & KG', ha='center', va='top', fontsize=8.2, fontweight='bold', color='#111111')
    ax.text(49.2, 49.1, 'Queryable corpus', ha='center', va='top', fontsize=7.5, color='#555555')

    ax.plot([61.2, 63.2], [55.2, 55.2], color=C['sim'], lw=0.9, ls=(0, (3, 2)))
    ax.add_patch(FancyBboxPatch((63.6, 51.6), 19.6, 8.6, boxstyle='round,pad=0.3,rounding_size=0.8',
                                facecolor='#F7FAFC', edgecolor='#8BB4D6', lw=0.9))
    ax.text(82.4, 59.3, 'SPARQL', ha='right', va='top', fontsize=7.2, fontweight='bold', color=C['sim'])
    sparql_txt = (
        'SELECT ?p ?f WHERE {\n'
        '  ?p :hasReflection ?r .\n'
        '  ?r :hasPeakDeviation ?d .\n'
        '  ?d a :StrainBroadening ;\n'
        '     :causedByFeature ?f . }'
    )
    ax.text(64.5, 58.5, sparql_txt, ha='left', va='top', fontsize=6.9, family='monospace',
            color='#222222', linespacing=1.28)
    ax.text(73.4, 50.7, '“Why is this peak broad?”', ha='center', va='top', fontsize=7.5,
            style='italic', color='#555555')

    ax.annotate('', xy=(28.0, 44.2), xytext=(28.0, 47.4),
                arrowprops=dict(arrowstyle='-|>', color=C['sim'], lw=1.0, mutation_scale=9))
    ax.plot([49.2, 49.2, 35.8, 35.8], [47.4, 45.8, 45.8, 44.2], color=C['sim'], lw=1.0)
    ax.annotate('', xy=(35.8, 44.0), xytext=(35.8, 45.0),
                arrowprops=dict(arrowstyle='-|>', color=C['sim'], lw=1.0, mutation_scale=9))
    ax.text(48.0, 46.3, 'Labels queried via SPARQL', ha='right', va='bottom', fontsize=7.1, color=C['sim'])

    ax.add_patch(FancyBboxPatch((24.6, 39.5), 16.4, 4.3, boxstyle='round,pad=0.25,rounding_size=0.6',
                                facecolor='#F5F9FC', edgecolor=C['sim'], lw=1.0))
    xm = np.linspace(0, 1, 90)
    ym = 0.08 + 0.85 * np.exp(-((xm - 0.25) / 0.03) ** 2) + 0.55 * np.exp(-((xm - 0.55) / 0.035) ** 2)
    ax.plot(25.7 + xm * 5.8, 40.3 + ym * 2.5, color=C['sim'], lw=0.85)
    ax.text(32.0, 41.0, ',', fontsize=9, color=C['sim'], fontweight='bold')
    for ic, sym in enumerate(('a', 'ε', 'B')):
        cx = 33.0 + ic * 1.75
        ax.add_patch(Rectangle((cx, 40.6), 1.55, 2.0, facecolor='white', edgecolor=C['sim'], lw=0.75))
        ax.text(cx + 0.775, 41.6, f'${sym}$', ha='center', va='center', fontsize=7.3, color='#111111')
    ax.text(39.4, 41.6, '···', ha='center', va='center', fontsize=8.5, color=C['sim'], fontweight='bold')
    ax.text(37.5, 38.8, 'Training pair', ha='center', va='top', fontsize=7.4, color=C['sim'], fontweight='bold')

    # (2) diagnose
    ax.add_patch(FancyBboxPatch((84.6, 38.8), 18.4, 11.4, boxstyle='round,pad=0.3,rounding_size=0.8',
                                facecolor='#FAFAFA', edgecolor='#D0D5DD', lw=0.95))
    step_badge(86.4, 48.4, 2, 'DIAGNOSE', None, C['ref'])
    ax.text(85.5, 46.7, f'Real-data misfit ({RWP_SYM}) vs. reference,\nsame decoder & fixed conditions',
            ha='left', va='top', fontsize=7.1, color='#444444', linespacing=1.2)
    bar_x, bar_y, bar_h = 85.5, 41.1, 1.75
    w_tot = 16.6
    w_phys = w_tot * (0.118 / 0.137)
    w_parm = w_tot - w_phys
    ax.add_patch(Rectangle((bar_x, bar_y), w_phys, bar_h, facecolor=C['true'], edgecolor='none'))
    ax.add_patch(Rectangle((bar_x + w_phys, bar_y), w_parm, bar_h, facecolor=C['sim'], edgecolor='none'))
    ax.text(bar_x + w_phys / 2, bar_y + bar_h / 2, '0.118', ha='center', va='center',
            fontsize=7.6, fontweight='bold', color='white')
    ax.text(bar_x + w_phys + w_parm / 2, bar_y + bar_h + 0.30, '+0.019', ha='center', va='bottom',
            fontsize=7.3, fontweight='bold', color=C['sim'])
    ax.text(bar_x, bar_y - 0.45, 'Forward model', ha='left', va='top', fontsize=7.2,
            fontweight='bold', color=C['true'])
    ax.text(bar_x + w_tot, bar_y - 0.45, 'Encoder', ha='right', va='top', fontsize=7.2,
            fontweight='bold', color=C['sim'])

    # (3) adapt on real data
    step_badge(1.8, 38.4, 3, 'ADAPT ON REAL DATA',
               'Reconstruction loss only · no labels\nIn-situ synchrotron XRD · Ti–6Al–4V', C['adapt'])

    ax.annotate('', xy=(3.8, 28.2), xytext=(0.6, 28.2),
                arrowprops=dict(arrowstyle='-|>', color=C['ref'], lw=1.2, mutation_scale=9))
    ax.text(2.1, 28.9, 'X-rays', ha='center', va='bottom', fontsize=7.2, color='#222222')
    ax.add_patch(Rectangle((3.9, 26.8), 0.85, 2.8, facecolor='#B0B7C0', edgecolor=C['ref'], lw=0.8))
    ax.text(3.8, 26.2, 'Heated\nsample', ha='center', va='top', fontsize=6.9, color=C['adapt'], linespacing=1.1)
    ax.plot([4.75, 6.8], [29.1, 32.4], color='#888888', lw=0.7, ls=(0, (2, 2)))
    ax.plot([4.75, 6.8], [27.3, 24.0], color='#888888', lw=0.7, ls=(0, (2, 2)))

    det_path = OUT / 'source_data' / 'detector_2d.png'
    if det_path.exists():
        det_im = np.asarray(Image.open(det_path))
        ax.imshow(det_im, extent=(6.8, 15.4, 23.9, 32.5), zorder=3)
    ax.add_patch(Rectangle((6.8, 23.9), 8.6, 8.6, facecolor='none', edgecolor=C['ref'], lw=0.9, zorder=4))
    ax.text(11.1, 23.1, '2D detector', ha='center', va='top', fontsize=7.5, color='#222222')

    # Azimuthal integration -> 1D real unlabeled pattern
    ax.annotate('', xy=(18.0, 28.2), xytext=(15.8, 28.2),
                arrowprops=dict(arrowstyle='-|>', color=C['ref'], lw=1.1, mutation_scale=9))
    ax.text(16.9, 28.8, '$\\int d\\chi$', ha='center', va='bottom', fontsize=7.8, color='#222222')

    xr = np.linspace(0, 1, 220)
    yr = (0.04 + 0.30 * np.exp(-((xr - 0.14) / 0.012) ** 2)
          + 0.72 * np.exp(-((xr - 0.22) / 0.012) ** 2)
          + 1.00 * np.exp(-((xr - 0.28) / 0.011) ** 2)
          + 0.36 * np.exp(-((xr - 0.45) / 0.013) ** 2)
          + 0.44 * np.exp(-((xr - 0.62) / 0.014) ** 2)
          + 0.25 * np.exp(-((xr - 0.80) / 0.015) ** 2))
    ax.plot([18.4, 18.4, 29.0], [32.4, 24.8, 24.8], color=C['ref'], lw=0.75)
    ax.plot(18.5 + xr * 10.3, 24.9 + yr * 7.0, color=C['ref'], lw=0.85)
    ax.text(29.0, 24.3, '2θ', ha='right', va='top', fontsize=7.2, color='#444444')
    ax.text(22.3, 23.1, 'Unlabeled real pattern', ha='center', va='top', fontsize=7.3,
            fontweight='bold', color='#222222')

    ax.plot([30.4, 30.4], [39.5, 28.2], color=C['sim'], lw=1.1)
    ax.annotate('', xy=(33.2, 28.2), xytext=(29.4, 28.2),
                arrowprops=dict(arrowstyle='-|>', color=C['adapt'], lw=1.2, mutation_scale=10))
    ax.add_patch(Circle((30.4, 28.2), 0.35, facecolor=C['ref'], edgecolor='none', zorder=6))
    ax.text(29.9, 28.9, 'Real', ha='right', va='bottom', fontsize=7.2, fontweight='bold', color=C['adapt'])

    enc_poly = Polygon([(33.4, 20.4), (44.0, 23.6), (44.0, 32.8), (33.4, 36.0)],
                       closed=True, facecolor='#1B365D', edgecolor='#10243E', lw=1.1, zorder=4)
    ax.add_patch(enc_poly)
    ax.text(38.7, 29.0, 'Encoder', ha='center', va='center', fontsize=10.0, fontweight='bold',
            color='white', zorder=5)
    ax.text(38.7, 26.9, '1D ConvNeXt', ha='center', va='center', fontsize=7.5,
            color='#D0E2F2', zorder=5)

    # predicted parameter vector
    ax.annotate('', xy=(46.2, 28.2), xytext=(44.3, 28.2),
                arrowprops=dict(arrowstyle='-|>', color=C['ref'], lw=1.1, mutation_scale=9))

    p_cells = ['$a$', '$c$', '$d$', '$\\epsilon$', '$B$', '$C_{\\ell m}$', '$f$', '$z$', '$b$']
    cw = 2.08
    cx0 = 46.4
    cy0, ch_p = 26.9, 2.6
    for ic, psym in enumerate(p_cells):
        w_i = 2.65 if psym == '$C_{\\ell m}$' else cw
        ax.add_patch(Rectangle((cx0, cy0), w_i, ch_p, facecolor='white', edgecolor='#334155', lw=0.85, zorder=4))
        ax.text(cx0 + w_i / 2, cy0 + ch_p / 2, psym, ha='center', va='center', fontsize=7.8, color='#111111', zorder=5)
        cx0 += w_i
    p_mid = (46.4 + cx0) / 2
    ax.text(p_mid, 26.1, 'Predicted physical parameters\n(27 scalars + 3 phase fractions)',
            ha='center', va='top', fontsize=7.3, color='#333333', linespacing=1.18)

    # step-1 parameter loss
    ax.add_patch(FancyBboxPatch((47.8, 33.8), 15.8, 2.5, boxstyle='round,pad=0.2,rounding_size=0.9',
                                facecolor='#F5F9FC', edgecolor=C['sim'], lw=1.0, zorder=4))
    ax.text(55.7, 35.05, 'Parameter loss (vs. labels)', ha='center', va='center',
            fontsize=7.4, fontweight='bold', color=C['sim'], zorder=5)
    ax.text(64.3, 35.05, 'Step 1 only', ha='left', va='center', fontsize=7.2, color=C['sim'])
    ax.plot([41.0, 55.7, 55.7], [41.6, 41.6, 36.5], color=C['sim'], lw=1.0)
    ax.annotate('', xy=(55.7, 29.7), xytext=(55.7, 33.7),
                arrowprops=dict(arrowstyle='-|>', color=C['sim'], lw=1.0, mutation_scale=9))

    ax.annotate('', xy=(68.0, 28.2), xytext=(cx0 + 0.3, 28.2),
                arrowprops=dict(arrowstyle='-|>', color=C['ref'], lw=1.1, mutation_scale=9))

    dec_poly = Polygon([(68.2, 23.6), (80.6, 20.2), (80.6, 36.2), (68.2, 32.8)],
                       closed=True, facecolor=C['true'], edgecolor='#007A59', lw=1.1, zorder=4)
    ax.add_patch(dec_poly)
    ax.text(74.4, 30.8, 'Decoder', ha='center', va='center', fontsize=10.0, fontweight='bold',
            color='white', zorder=5)
    ax.text(74.4, 28.5, 'Differentiable\nGSAS-II', ha='center', va='center', fontsize=7.3,
            color='#E6F7F2', linespacing=1.12, zorder=5)
    ax.text(74.4, 25.8, 'Fixed physics\n(not trained)', ha='center', va='center', fontsize=7.2,
            fontweight='bold', color='white', linespacing=1.12, zorder=5)

    ax.annotate('', xy=(82.8, 28.2), xytext=(80.9, 28.2),
                arrowprops=dict(arrowstyle='-|>', color=C['ref'], lw=1.1, mutation_scale=9))
    ax.add_patch(FancyBboxPatch((83.1, 23.4), 19.8, 9.8, boxstyle='round,pad=0.25,rounding_size=0.7',
                                facecolor='white', edgecolor=C['ref'], lw=0.95, zorder=3))
    ax.text(93.0, 33.9, 'Decoded pattern', ha='center', va='bottom', fontsize=8.4, fontweight='bold', color='#111111')
    xd = np.linspace(0, 1, 180)
    yd_calc = (0.06 + 0.28 * np.exp(-((xd - 0.14) / 0.015) ** 2)
               + 0.45 * np.exp(-((xd - 0.24) / 0.015) ** 2)
               + 0.95 * np.exp(-((xd - 0.31) / 0.014) ** 2)
               + 0.34 * np.exp(-((xd - 0.62) / 0.016) ** 2)
               + 0.24 * np.exp(-((xd - 0.84) / 0.018) ** 2))
    ax.plot(84.0 + xd * 18.0, 26.8 + yd_calc * 4.5, color=C['true'], lw=1.05, zorder=4)
    ax.plot(84.0 + xd[::4] * 18.0, 26.8 + yd_calc[::4] * 4.5, 'o', ms=1.4, color=C['ref'], zorder=5)
    res_d = 0.22 * np.sin(xd * 45) * np.exp(-((xd - 0.31) / 0.04) ** 2)
    ax.plot(84.0 + xd * 18.0, 24.8 + res_d * 1.5, color='#666666', lw=0.65, zorder=4)
    ax.text(84.2, 32.1, '— Decoded', fontsize=7.2, fontweight='bold', color=C['true'], va='center')
    ax.text(92.4, 32.1, '• Observed', fontsize=7.2, fontweight='bold', color=C['ref'], va='center')

    # Reconstruction loss feedback loop (Decoded -> Reconstruction loss -> Update Encoder)
    ax.plot([93.0, 93.0, 86.2], [23.3, 17.5, 17.5], color=C['ref'], lw=1.25)
    ax.add_patch(FancyBboxPatch((54.5, 16.1), 31.7, 2.8, boxstyle='round,pad=0.2,rounding_size=1.0',
                                facecolor='white', edgecolor=C['ref'], lw=1.15, zorder=5))
    ax.text(70.35, 17.5, f'Reconstruction loss {RWP_SYM}(observed, decoded)', ha='center', va='center',
            fontsize=8.0, fontweight='bold', color='#111111', zorder=6)
    ax.text(70.35, 15.3, 'Used in Steps 1–3 · simulated input in Step 1, unlabeled real input in Steps 2 & 3',
            ha='center', va='top', fontsize=7.2, color='#555555')
    ax.plot([54.5, 30.4, 30.4], [17.5, 17.5, 28.2], color=C['ref'], lw=1.25)
    ax.annotate('', xy=(38.7, 22.0), xytext=(38.7, 17.5),
                arrowprops=dict(arrowstyle='-|>', color=C['ref'], lw=1.25, mutation_scale=10))
    ax.text(39.6, 19.8, 'Update encoder\n(decoder stays fixed)', ha='left', va='center',
            fontsize=7.3, fontweight='bold', color='#222222', linespacing=1.15)

    # (4) apply
    step_badge(1.8, 11.8, 4, 'APPLY', 'Evaluate on held-out &\nunlabeled in-situ runs', C['ref'])

    # physical trajectories card
    ax.add_patch(FancyBboxPatch((18.8, 0.8), 41.4, 12.8, boxstyle='round,pad=0.3,rounding_size=0.8',
                                facecolor='#FAFAFA', edgecolor='#D0D5DD', lw=0.95))
    ax.text(20.0, 12.4, 'Physical trajectories on real runs', ha='left', va='center',
            fontsize=8.4, fontweight='bold', color='#111111')
    ax.text(20.0, 10.6, '• Reference', fontsize=7.2, fontweight='bold', color=C['ref'], va='center')
    ax.text(30.2, 10.6, '-- Before adaptation', fontsize=7.2, fontweight='bold', color=C['sim'], va='center')
    ax.text(46.2, 10.6, '— After adaptation', fontsize=7.2, fontweight='bold', color=C['adapt'], va='center')

    xt = np.linspace(0, 1, 100)
    yt_ref = 1.0 / (1.0 + np.exp(-(xt - 0.45) * 8.0))
    yt_sim = yt_ref * 0.88 + 0.20
    yt_adp = yt_ref * 0.97 + 0.02
    ax.plot([22.2, 22.2, 58.2], [9.4, 3.8, 3.8], color=C['ref'], lw=0.8)
    ax.plot(22.7 + xt[::6] * 34.8, 4.3 + yt_ref[::6] * 4.6, 'o', ms=2.2, color=C['ref'], zorder=5)
    ax.plot(22.7 + xt * 34.8, 4.3 + yt_sim * 4.6, color=C['sim'], lw=1.25, ls=(0, (4, 2)), zorder=4)
    ax.plot(22.7 + xt * 34.8, 4.3 + yt_adp * 4.6, color=C['adapt'], lw=1.6, zorder=4)
    ax.text(21.6, 6.7, '$a, T$', ha='right', va='center', fontsize=7.5, color='#222222')
    ax.text(58.2, 3.4, 'Time', ha='right', va='top', fontsize=7.1, color='#444444')
    ax.text(39.5, 1.75, 'β-Ti64 lattice parameter & T closer in 2/2 held-out runs (12/12 AM runs)',
            ha='center', va='center', fontsize=7.2, fontweight='bold', color=C['adapt'])

    # refinement initialization card
    ax.add_patch(FancyBboxPatch((61.8, 0.8), 41.1, 12.8, boxstyle='round,pad=0.3,rounding_size=0.8',
                                facecolor='#FAFAFA', edgecolor='#D0D5DD', lw=0.95))
    ax.text(63.0, 12.4, 'Initialize Rietveld refinement', ha='left', va='center',
            fontsize=8.4, fontweight='bold', color='#111111')
    ax.text(63.0, 10.6, '— Encoder start', fontsize=7.2, fontweight='bold', color=C['sim'], va='center')
    ax.text(77.8, 10.6, '-- CIF start', fontsize=7.2, fontweight='bold', color=C['cif'], va='center')

    xs = np.linspace(0, 1, 120)
    yc_cif = 0.16 + 0.80 * np.exp(-xs * 3.2)
    yc_enc = 0.06 + 0.34 * np.exp(-xs * 14.0)
    ax.plot([65.0, 65.0, 100.8], [9.4, 3.8, 3.8], color=C['ref'], lw=0.8)
    ax.plot(65.3 + xs * 34.8, 4.2 + yc_cif * 4.9, color=C['cif'], lw=1.25, ls=(0, (4, 2)), zorder=4)
    ax.plot(65.3 + xs * 34.8, 4.2 + yc_enc * 4.9, color=C['sim'], lw=1.6, zorder=5)
    x52 = 65.3 + (52 / 300) * 34.8
    x254 = 65.3 + (254 / 300) * 34.8
    ax.plot([x52, x52], [3.8, 8.9], color=C['sim'], lw=0.9, ls=':')
    ax.plot([x254, x254], [3.8, 8.9], color=C['cif'], lw=0.9, ls=':')
    ax.text(x52, 3.45, '52', ha='center', va='top', fontsize=7.4, fontweight='bold', color=C['sim'])
    ax.text(x254, 3.45, '254', ha='center', va='top', fontsize=7.4, fontweight='bold', color=C['ref'])
    ax.text(64.4, 6.7, RWP_SYM, ha='right', va='center', fontsize=7.5, color='#222222')
    ax.text(101.0, 3.45, 'Steps', ha='right', va='top', fontsize=7.1, color='#444444')
    ax.text(82.3, 1.75, 'Converges in 52 vs. 254 steps (faster in all 14 runs)',
            ha='center', va='center', fontsize=7.2, fontweight='bold', color=C['sim'])

    save(fig, 'graphical_abstract')


# fig_test_fit: synthetic test set performance
def fig_test_fit():
    import json, torch
    from xrd_data import XRDDataModule
    from xrd_model import LitXRDEncoder
    from xrd_targets import LATENT_SPEC, PHASES
    from bkg_fit import cheb_basis_2theta, fit_scale_bkg, peaks_only, rwp as rwp_of

    csv = OUT / 'source_data' / 'fig_test_fit_test_predictions.csv'
    ckpt = find_ckpt()
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    ck = torch.load(ckpt, map_location=dev, weights_only=False)
    dmh = dict(ck.get('datamodule_hyper_parameters') or {})
    if not dmh:
        cfg = Path(ckpt).resolve().parent.parent / 'config.json'
        c = json.loads(cfg.read_text())
        dmh = {k: c[k] for k in ('val_frac', 'test_frac', 'seed', 'noise', 'noise_counts_lo', 'noise_counts_hi',
                                 'noise_gauss_lo', 'noise_gauss_hi', 'noise_corr', 'noise_corr_len') if k in c}
    keep = ('val_frac', 'test_frac', 'seed', 'noise', 'noise_counts_lo', 'noise_counts_hi',
            'noise_gauss_lo', 'noise_gauss_hi', 'noise_corr', 'noise_corr_len')
    dm = XRDDataModule(a.cache, batch_size=128, num_workers=0, **{k: dmh[k] for k in keep if k in dmh})
    dm.setup()
    mu_ck, sd_ck = ck['state_dict']['mu'].double().numpy(), ck['state_dict']['sd'].double().numpy()
    rel = max(np.max(np.abs(mu_ck - dm.mu) / np.maximum(np.abs(dm.mu), 1e-6)),
              np.max(np.abs(sd_ck - dm.sd) / np.maximum(np.abs(dm.sd), 1e-6)))
    if rel > 1e-5:
        raise RuntimeError(f'standardisation stats differ from the checkpoint ({rel:.1e})')
    model = LitXRDEncoder.load_from_checkpoint(
        ckpt, map_location=dev, tth_grid=dm.tth, scalar_mu=dm.mu,
        scalar_sd=dm.sd, recon_weight=0.5, strict=False
    ).to(dev).eval()
    fm = model.forward_model
    basis = cheb_basis_2theta(fm.two_theta).to(dev)
    tth = dm.tth
    te = dm.ds_te

    def batch(ii):
        it = [te[i] for i in ii]
        x = torch.stack([t['x'] for t in it]).to(dev)
        yo = x.squeeze(1).double()
        Cn = torch.stack([t['noise_C'] for t in it]).to(dev).unsqueeze(1)
        sg = torch.stack([t['noise_sigma'] for t in it]).to(dev).unsqueeze(1)
        var = (yo.clamp(min=0) / Cn.clamp(min=1e-30) + sg ** 2).clamp(min=1e-30)
        return it, x, yo, var

    @torch.no_grad()
    def evaluate(ii):
        it, x, yo, var = batch(ii)
        w = 1.0 / var
        y_sc = torch.stack([t['y_scalar'] for t in it]).to(dev)
        y_sx = torch.stack([t['y_simplex'] for t in it]).to(dev)
        p_sc, logits = model(x, None)
        fits = {}
        for tag, (sc, lg) in (('encoder', (p_sc, logits)), ('true', (y_sc, torch.log(y_sx.clamp(min=1e-12))))):
            lat = model.to_latent_dict(sc, lg)
            yp, _ = fit_scale_bkg(peaks_only(fm, lat), yo, w, basis)
            fits[tag] = (yp, rwp_of(yp, yo, w))
        return it, yo, var.sqrt(), fits, p_sc, logits, y_sc, y_sx

    def physical(v):
        v = v * dm.sd + dm.mu
        for i, l in enumerate(LATENT_SPEC):
            if l.transform == 'log':
                v[:, i] = np.exp(v[:, i])
        return v

    if a.reuse_test and csv.exists():
        D = pd.read_csv(csv)
    else:
        rows = []
        for b0 in range(0, len(te), 128):
            ii = list(range(b0, min(b0 + 128, len(te))))
            it, yo, sg, fits, p_sc, logits, y_sc, y_sx = evaluate(ii)
            P, T = physical(p_sc.double().cpu().numpy()), physical(y_sc.double().cpu().numpy())
            ps, ts = torch.softmax(logits, -1).cpu().numpy(), y_sx.cpu().numpy()
            for k, i in enumerate(ii):
                r = {'test_index': i, 'cache_index': int(te.idx[i]),
                     'rwp_encoder': float(fits['encoder'][1][k]), 'rwp_true': float(fits['true'][1][k])}
                for j, l in enumerate(LATENT_SPEC):
                    r[f'true__{l.key}'], r[f'pred__{l.key}'] = T[k, j], P[k, j]
                for j, p in enumerate(PHASES):
                    r[f'true__frac_{p}'], r[f'pred__frac_{p}'] = ts[k, j], ps[k, j]
                rows.append(r)
            print(f'    test set {min(b0 + 128, len(te))}/{len(te)}', flush=True)
        D = pd.DataFrame(rows)
        D.to_csv(csv, index=False)

    lines = [
        f'{len(D)} simulated test patterns; R_wp with exact noise weights, scale + background fitted:',
        f'  at the encoder prediction  median {D.rwp_encoder.median():.4f} '
        f'[{D.rwp_encoder.quantile(.25):.4f}, {D.rwp_encoder.quantile(.75):.4f}]',
        f'  at the true parameters     median {D.rwp_true.median():.4f} '
        f'[{D.rwp_true.quantile(.25):.4f}, {D.rwp_true.quantile(.75):.4f}]   (noise floor)',
        '',
        f'{"parameter":26s}{"MAE":>12s}{"R^2":>8s}',
    ]
    for key in [c[6:] for c in D.columns if c.startswith('true__')]:
        t, p = D[f'true__{key}'], D[f'pred__{key}']
        r2 = 1 - ((t - p) ** 2).sum() / max(((t - t.mean()) ** 2).sum(), 1e-300)
        lines.append(f'{key:26s}{(t - p).abs().mean():12.4g}{r2:8.3f}')
    (OUT / 'source_data' / 'fig_test_fit_summary.txt').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines[:3]))

    from scipy.signal import find_peaks
    rq = D.rwp_encoder.rank(pct=True)
    cand = D[(rq >= 0.4) & (rq <= 0.6)].copy()
    cand['n_refl'] = [len(find_peaks(te.X[int(j)], prominence=0.02 * te.X[int(j)].max())[0])
                      for j in cand.cache_index]
    cand['dist'] = (cand.rwp_encoder - D.rwp_encoder.median()).abs()
    row = cand.sort_values(['n_refl', 'dist'], ascending=[False, True]).iloc[0]
    it, yo, sg, fits, *_ = evaluate([int(row.test_index)])
    yo, sg = yo[0].cpu().numpy(), sg[0].cpu().numpy()
    ye, yt = fits['encoder'][0][0].cpu().numpy(), fits['true'][0][0].cpu().numpy()

    fig = plt.figure(figsize=(W2, 92 * MM))
    gs = fig.add_gridspec(2, 2, height_ratios=[3.8, 1.35], width_ratios=[1.05, 2.25], hspace=0.10, wspace=0.34)

    # (a) test-set R_wp distribution
    axh = fig.add_subplot(gs[:, 0])
    bins = np.linspace(0, np.nanpercentile(D.rwp_encoder, 99.2), 46)
    axh.hist(D.rwp_true, bins=bins, color=C['true_syn'], alpha=0.52, lw=0, zorder=2,
             label=f'True parameters\n(median {D.rwp_true.median():.3f})')
    axh.hist(D.rwp_true, bins=bins, histtype='step', color=C['true_syn'], lw=1.05, zorder=4)
    axh.hist(D.rwp_encoder, bins=bins, color=C['sim'], alpha=0.50, lw=0, zorder=3,
             label=f'Encoder\n(median {D.rwp_encoder.median():.3f})')
    axh.hist(D.rwp_encoder, bins=bins, histtype='step', color=C['sim'], lw=1.05, zorder=4)
    axh.axvline(D.rwp_true.median(), color=C['true_syn'], lw=1.15, ls=(0, (3.5, 2)), zorder=5)
    axh.axvline(D.rwp_encoder.median(), color=C['sim'], lw=1.15, ls=(0, (3.5, 2)), zorder=5)
    axh.set_xlim(0, bins[-1])
    axh.set_xlabel(RWP_SYM)
    axh.set_ylabel('Test diffractograms')
    axh.legend(loc='upper right', handlelength=1.2, labelspacing=0.45, borderaxespad=0.2)
    panel(axh, 'a', dx=-36, dy=6)

    # (b) median test pattern fit
    ax = fig.add_subplot(gs[0, 1])
    ax.plot(tth, yo, 'o', ms=1.6, mfc='none', mec=C['ref'], mew=0.55, label='Simulated', zorder=2)
    ax.plot(tth, ye, color=C['sim'], lw=1.1,
            label=f'Encoder ({RWP_SYM} = {row.rwp_encoder:.3f})', zorder=3)
    ax.plot(tth, yt, color=C['true_syn'], lw=1.05, ls=(0, (3.8, 1.8)),
            label=f'True parameters ({RWP_SYM} = {row.rwp_true:.3f})', zorder=4)
    ymax = float(yo.max())
    tk = bragg_2theta({'steel_a': row['true__steel__lat_a'], 'alpha_a': row['true__alpha__lat_a'],
                       'alpha_c': row['true__alpha__lat_c'], 'beta_a': row['true__beta__lat_a']})
    shown = [p for p in PH if row[f'true__frac_{p}'] > 0.02]
    base = min(yo.min(), ye.min(), yt.min()) - 0.075 * ymax
    for i, p in enumerate(shown):
        xt = np.array([v for v in tk[p] if tth[0] <= v <= tth[-1]])
        yk = base - i * 0.085 * ymax
        ax.plot(xt, np.full_like(xt, yk), '|', ms=4.5, mew=0.9, color=C[p])
        ax.text(tth[-1] + 0.12, yk, PH_LBL[p], va='center', ha='left', fontsize=8.0, color=C[p], fontweight='medium')
    ax.set_xlim(tth[0], tth[-1])
    ax.set_ylim(base - (len(shown) - 0.35) * 0.085 * ymax, 1.07 * ymax)
    ax.set_ylabel('Intensity (normalized)')
    ax.tick_params(labelbottom=False)
    ax.legend(loc='upper right', handlelength=2.1, markerscale=2.0, borderaxespad=0.2)
    panel(ax, 'b', dx=-38, dy=6)

    axr = fig.add_subplot(gs[1, 1], sharex=ax)
    axr.axhline(0, color=C['light'], lw=0.7)
    axr.plot(tth, (yo - ye) / sg, color=C['sim'], lw=0.75, zorder=3)
    axr.plot(tth, (yo - yt) / sg, color=C['true_syn'], lw=0.75, ls=(0, (3.5, 1.5)), zorder=4)
    dmax = max(np.nanmax(np.abs((yo - yc) / sg)) for yc in (ye, yt))
    axr.set_ylim(-1.12 * dmax, 1.12 * dmax)
    axr.yaxis.set_major_locator(mpl.ticker.MaxNLocator(nbins=3, symmetric=True, integer=True))
    axr.set_ylabel('Δ/σ')
    axr.set_xlabel(TTH_LBL)
    fig.align_ylabels([ax, axr])

    source(pd.DataFrame({'two_theta': tth, 'simulated': yo, 'sigma': sg, 'encoder': ye, 'true_parameters': yt}),
           'fig_test_fit_pattern')
    NOTES.append(
        f'fig_test_fit: {len(D)} simulated test patterns; median R_wp {D.rwp_encoder.median():.4f} (encoder) vs '
        f'{D.rwp_true.median():.4f} (true parameters, noise floor). Example cache index {int(row.cache_index)}: '
        f'R_wp = {row.rwp_encoder:.4f} vs {row.rwp_true:.4f}.'
    )
    save(fig, 'fig_test_fit')


# fig2_decomposition: misfit decomposition and parameter errors
def noise_floor(rows):
    d = np.load(a.npz)
    m = (d['tth'] >= a.window[0]) & (d['tth'] <= a.window[1])
    I, S = d['I'][rows][:, m].astype(float), d['sigma'][rows][:, m].astype(float)
    ok = np.isfinite(S) & (S > 0) & (S < 1e3)
    w = np.where(ok, 1.0 / np.where(ok, S, 1.0) ** 2, 0.0)
    return np.sqrt(ok.sum(1) / (w * np.where(ok, I, 0.0) ** 2).sum(1))


def esd_scale(rows_by_run):
    d = np.load(a.npz)
    m = (d['tth'] >= a.window[0]) & (d['tth'] <= a.window[1])
    out = []
    for rows in rows_by_run:
        if len(rows) < 3:
            continue
        I, S = d['I'][rows][:, m].astype(float), d['sigma'][rows][:, m].astype(float)
        z = (I[1:] - I[:-1]) / np.sqrt(S[1:] ** 2 + S[:-1] ** 2)
        z = np.where(np.isfinite(z), z, np.nan)
        out.append(1.4826 * np.nanmedian(np.abs(z - np.nanmedian(z, 1, keepdims=True)), 1))
    return np.concatenate(out) if out else np.array([np.nan])


def fig2_decomposition():
    F = read_reffit(a.comparison)
    F = F[F.folder.map(lambda f: f in LABEL)]
    c_rv = f'rwp_rietveld_values_their_instrument{WIN}'
    c_en = f'rwp_encoder_rietveld_parameter_set_their_instrument{WIN}'
    F = F.assign(rexp=noise_floor(F.index.to_numpy()))
    order = lambda f: F[F.folder == f].index.to_numpy()[
        np.argsort(DF.loc[F.index[F.folder == f], 'GE_filenumber'].to_numpy())
    ]
    zs = esd_scale([order(f) for f in F.folder.unique()])
    med = {'noise': float(F.rexp.median()), 'rv': float(F[c_rv].median()), 'enc': float(F[c_en].median())}

    fig = plt.figure(figsize=(W2 * 1.12, 108 * MM))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.28, 1.10, 1.30], wspace=0.58)

    # (a) Median R_wp ladder
    ax = fig.add_subplot(gs[0])
    steps = [
        ('Noise\nfloor', med['noise'], C['cif']),
        ('Reference\n(Rietveld)', med['rv'], C['ref']),
        ('Encoder', med['enc'], C['sim']),
    ]
    x_val_pos = (-0.06, 0.96, 2.00)
    for i, (lbl, v, col) in enumerate(steps):
        ax.plot([i - 0.22, i + 0.22], [v, v], lw=2.4, color=col, solid_capstyle='butt', zorder=3)
        ax.text(x_val_pos[i], v + 0.0038, f'{v:.3f}', ha='center', va='bottom',
                fontsize=7.6, fontweight='bold', color=col)

    ax.annotate('', xy=(1 - 0.25, med['rv']), xytext=(0 + 0.26, med['noise']),
                arrowprops=dict(arrowstyle='-|>', color=C['ref'], lw=1.0, mutation_scale=8, shrinkA=1, shrinkB=1))
    ax.text(0.62, 0.056, f'Physics gap\n+{med["rv"] - med["noise"]:.3f}',
            ha='left', va='center', fontsize=7.6, color=C['ref'], linespacing=1.15)

    ax.annotate('', xy=(2 - 0.25, med['enc']), xytext=(1 + 0.25, med['rv']),
                arrowprops=dict(arrowstyle='-|>', color=C['sim'], lw=1.0, mutation_scale=8, shrinkA=1, shrinkB=1))
    ax.text(1.88, med['rv'] - 0.004, f'Parameter gap\n+{med["enc"] - med["rv"]:.3f}',
            ha='center', va='top', fontsize=7.6, color=C['sim'], linespacing=1.15)

    ax.set_xticks(range(3), [s[0] for s in steps], fontsize=7.1, linespacing=1.1)
    ax.set_xlim(-0.42, 2.42)
    ax.set_ylim(0, 0.160)
    ax.set_ylabel(f'{RWP_SYM} (median over frames)')
    ax.set_title('Medians', loc='left', fontweight='bold')
    panel(ax, 'a', dx=-36, dy=6)
    source(pd.DataFrame([
        ('noise_floor', med['noise']),
        ('rietveld_values', med['rv']),
        ('encoder_same_parameters', med['enc']),
        ('physics_gap', med['rv'] - med['noise']),
        ('parameter_gap', med['enc'] - med['rv']),
    ], columns=['quantity', 'median_rwp']), 'fig2a_medians')

    # (b) Per-run decomposition
    ax = fig.add_subplot(gs[1])
    runs = sorted(F.folder.unique(), key=lambda f: (DF.loc[DF.folder == f, 'group'].iloc[0] != 'W',
                                                     natural_key(seq_label(f))))
    recs = []
    for y, f in enumerate(runs):
        S = F[F.folder == f]
        rn, rr, re_ = S.rexp.median(), S[c_rv].median(), S[c_en].median()
        ax.plot([rn, rr], [y, y], color=C['light'], lw=1.5, zorder=1)
        ax.plot([rr, re_], [y, y], color=C['sim_fill'], lw=1.8, zorder=1)
        ax.plot(rn, y, '|', ms=6.0, mew=1.2, color=C['cif'], zorder=3)
        ax.plot(rr, y, 'o', ms=4.0, mfc='white', mec=C['ref'], mew=1.0, zorder=3)
        ax.plot(re_, y, 'o', ms=4.0, color=C['sim'], zorder=4)
        recs.append((seq_label(f), len(S), rn, rr, re_))
    ax.set_yticks(range(len(runs)), [seq_label(f) for f in runs], fontsize=7.8)
    ax.invert_yaxis()
    ax.set_xlim(0, 0.255)
    ax.set_xticks([0.0, 0.1, 0.2])
    ax.set_xlabel(f'{RWP_SYM} (median per run)')
    ax.legend(
        handles=[
            Line2D([], [], ls='none', marker='|', ms=6, mew=1.2, color=C['cif'], label='Noise floor'),
            Line2D([], [], ls='none', marker='o', ms=4.0, mfc='white', mec=C['ref'], mew=1.0, label='Reference'),
            Line2D([], [], ls='none', marker='o', ms=4.0, color=C['sim'], label='Encoder'),
        ],
        loc='upper center', bbox_to_anchor=(0.42, -0.18), ncol=3, fontsize=7.8,
        handletextpad=0.25, columnspacing=0.85,
    )
    ax.set_title('Per run', loc='left', fontweight='bold')
    panel(ax, 'b', dx=-62, dy=6)
    T_ = pd.DataFrame(recs, columns=['run', 'frames', 'rwp_noise_floor', 'rwp_rietveld_values', 'rwp_encoder'])
    source(T_, 'fig2b_per_run')
    n_par = int(((T_.rwp_encoder - T_.rwp_rietveld_values) > (T_.rwp_rietveld_values - T_.rwp_noise_floor)).sum())

    # (c) parameter differences vs. reference (lattice in pm, weight fractions dimensionless)
    P = predictions(a.latents)
    keep = F.index.to_numpy()
    J = DF.loc[keep]
    Pk = P.loc[keep]
    sub = GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[2], height_ratios=[1.25, 1.0], hspace=0.68)

    axl = fig.add_subplot(sub[0])
    data, lbls, recs = [], [], []
    for q, lbl, pres, held in QTY[:N_LATTICE]:
        m = J[f'ref__{q}'].notna()
        if pres:
            m &= J[pres] > 0.02
        if held:
            m &= ~J.held_beta
        dv = 100 * (Pk.loc[m, q] - J.loc[m, f'ref__{q}'])  # Angstrom -> pm
        data.append(dv.to_numpy())
        lbls.append(lbl)
        recs.append((q, int(m.sum()), dv.median(), dv.abs().mean(),
                     np.corrcoef(Pk.loc[m, q], J.loc[m, f'ref__{q}'])[0, 1]))
    axl.axvline(0, color=C['ref'], lw=0.75, ls=(0, (3, 2)), zorder=1)
    axl.boxplot(
        data, vert=False, widths=0.56, showfliers=False, patch_artist=True,
        medianprops=dict(color=C['sim'], lw=1.6),
        boxprops=dict(facecolor=C['sim_fill'], edgecolor=C['ref'], lw=0.7),
        whiskerprops=dict(color=C['ref'], lw=0.7),
        capprops=dict(color=C['ref'], lw=0.7),
    )
    axl.set_yticks(range(1, len(lbls) + 1), lbls, fontsize=8.0)
    axl.invert_yaxis()
    axl.set_xlabel('Encoder − reference (pm)')
    axl.set_title('Lattice parameters', loc='left', fontweight='bold')
    panel(axl, 'c', dx=-52, dy=6)

    axf = fig.add_subplot(sub[1])
    dataf, lf = [], []
    for p in PH:
        dv = Pk[f'wt_{p}'] - J[f'ref__wt_{p}']
        dataf.append(dv.to_numpy())
        lf.append(PH_LBL[p])
        recs.append((f'wt_{p}', len(dv), dv.median(), dv.abs().mean(),
                     np.corrcoef(Pk[f'wt_{p}'], J[f'ref__wt_{p}'])[0, 1]))
    axf.axvline(0, color=C['ref'], lw=0.75, ls=(0, (3, 2)), zorder=1)
    axf.boxplot(
        dataf, vert=False, widths=0.56, showfliers=False, patch_artist=True,
        medianprops=dict(color=C['sim'], lw=1.6),
        boxprops=dict(facecolor=C['sim_fill'], edgecolor=C['ref'], lw=0.7),
        whiskerprops=dict(color=C['ref'], lw=0.7),
        capprops=dict(color=C['ref'], lw=0.7),
    )
    axf.set_yticks(range(1, 4), lf, fontsize=8.0)
    axf.invert_yaxis()
    axf.set_xlim(-0.14, 0.14)
    axf.set_xticks([-0.10, 0.00, 0.10], ['−0.10', '0.00', '0.10'])
    axf.set_xticks([-0.05, 0.05], minor=True)
    axf.set_xlabel('Encoder − reference\n(weight fraction)')
    axf.set_title('Weight fractions', loc='left', fontweight='bold')

    T = pd.DataFrame(recs, columns=['quantity', 'n_frames', 'median_difference', 'mean_abs_difference', 'correlation'])
    source(T, 'fig2c_parameters')
    NOTES.append(
        f'fig2_decomposition: {len(F)} frames of {F.folder.nunique()} runs; median R_wp noise floor '
        f'{med["noise"]:.4f}, reference {med["rv"]:.4f} (physics gap {med["rv"] - med["noise"]:+.4f}), '
        f'encoder {med["enc"]:.4f} (parameter gap {med["enc"] - med["rv"]:+.4f}; ESD scale {np.nanmedian(zs):.2f}; '
        f'parameter gap > physics gap in {n_par}/{len(T_)} runs).'
    )
    save(fig, 'fig2_decomposition')


# fig4_adaptation: label-free adaptation summary per run and quantity
def loso(kind):
    out = {}
    if kind == 'reffit':
        for d in sorted(glob.glob(str(paths.COMPARISON / 'adapted_encoder_lo*'))):
            f = Path(d) / 'per_frame.csv'
            if f.exists():
                out[Path(d).name.split('adapted_encoder_lo', 1)[1]] = f
    else:
        for f in sorted(glob.glob(str(paths.ADAPT_VW / 'adapt_vw_fixrietveld_lo*_predictions_per_frame.csv'))):
            out[re.search(r'_lo(.+)_predictions_per_frame', Path(f).name).group(1)] = Path(f)
    return out


def pct_change(eb, ea):
    return 100 * (ea.mean() - eb.mean()) / eb.mean() if len(eb) and eb.mean() > 0 else np.nan


def block_ci(eb, ea):
    n = len(eb)
    if n < 3:
        return np.nan, np.nan
    L = max(1, min(a.block, n))
    nb, starts = math.ceil(n / L), np.arange(n - L + 1)
    out = np.empty(a.boot)
    for b in range(a.boot):
        idx = (RNG.choice(starts, nb)[:, None] + np.arange(L)).ravel()[:n]
        out[b] = pct_change(eb[idx], ea[idx])
    return tuple(np.nanpercentile(out, [2.5, 97.5]))


def fig4_adaptation():
    col = f'rwp_encoder_rietveld_parameter_set_their_instrument{WIN}'
    ref_col = f'rwp_rietveld_values_their_instrument{WIN}'
    F0, F1 = read_reffit(a.comparison), read_reffit(a.comparison_adapted)
    P0, P1 = predictions(a.latents), predictions(a.predictions_adapted)
    LR, LP = loso('reffit'), loso('latents')
    held_am = set(LR) & set(LP)
    if held_am:
        for run in held_am:
            Fr = read_reffit(LR[run])
            F1 = F1.drop(F1.index[F1.folder == run], errors='ignore')
            F1 = pd.concat([F1, Fr[Fr.folder == run]])
            Pr = predictions(LP[run])
            rows_r = DF.index[DF.folder == run]
            P1.loc[rows_r] = Pr.loc[rows_r]
    am_tag = 'held out one at a time' if held_am else 'adapted on, unlabeled'
    scored = set(F0.folder) & set(F1.folder)
    runs_W = sorted([f for f in LABEL if f in scored and DF.loc[DF.folder == f, 'group'].iloc[0] == 'W'],
                    key=lambda f: natural_key(seq_label(f)))
    runs_V = sorted([f for f in LABEL if f in scored and f not in runs_W],
                    key=lambda f: natural_key(seq_label(f)))
    if held_am:
        runs_V = [f for f in runs_V if f in held_am]

    fig = plt.figure(figsize=(W2 * 1.06, 114 * MM))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.32], wspace=0.52)

    # (a) R_wp per run before -> after
    ax = fig.add_subplot(gs[0])
    rows, y, yt, ylab, ycol = [], 0.0, [], [], []
    for grp_runs, heading, lc in ((runs_W, 'Held out: wrought', C['adapt']),
                                  (runs_V, f'AM runs ({am_tag})', C['ref'])):
        ax.text(0.02, y - 0.12, heading, transform=ax.get_yaxis_transform(),
                fontsize=8.0, fontweight='bold', ha='left', va='bottom', color=lc)
        y -= 0.95
        for f in grp_runs:
            ib, ia = F0.index[F0.folder == f], F1.index[F1.folder == f]
            rb, ra = F0.loc[ib, col].median(), F1.loc[ia, col].median()
            rr = F0.loc[ib, ref_col].median()
            ax.annotate('', xy=(ra, y), xytext=(rb, y),
                        arrowprops=dict(arrowstyle='-|>', color=C['adapt'], lw=1.0,
                                        mutation_scale=7, shrinkA=2.0, shrinkB=2.0))
            ax.plot(rb, y, 'o', ms=3.8, mfc='white', mec=C['sim'], mew=1.0, zorder=3)
            ax.plot(ra, y, 'o', ms=3.8, color=C['adapt'], zorder=4)
            ax.plot(rr, y, '|', ms=6.5, mew=1.3, color=C['ref'], zorder=5)
            yt.append(y)
            ylab.append(seq_label(f))
            ycol.append(lc)
            rows.append((seq_label(f), heading, rb, ra, rr, len(ib)))
            y -= 1.0
        y -= 0.65
    ax.set_yticks(yt, ylab, fontsize=7.8)
    for t, c in zip(ax.get_yticklabels(), ycol):
        t.set_color(c)
    ax.set_ylim(y + 0.4, 0.7)
    ax.set_xlabel(f'{RWP_SYM} (median per run)')
    ax.set_title('Fit before and after adaptation', loc='left', fontweight='bold')
    ax.legend(
        handles=[
            Line2D([], [], ls='none', marker='o', ms=3.8, mfc='white', mec=C['sim'], mew=1.0, label='Before adaptation'),
            Line2D([], [], ls='none', marker='o', ms=3.8, color=C['adapt'], label='After adaptation'),
            Line2D([], [], ls='none', marker='|', ms=6.5, mew=1.3, color=C['ref'], label='Reference'),
        ],
        loc='upper center', bbox_to_anchor=(0.45, -0.14), ncol=3, fontsize=7.6,
        handletextpad=0.25, columnspacing=0.80,
    )
    panel(ax, 'a', dx=-62, dy=6)
    source(pd.DataFrame(rows, columns=['run', 'set', 'rwp_before', 'rwp_after', 'rwp_rietveld_values', 'n_frames']),
           'fig4a_rwp_per_run')

    # (b) Relative change in MAE vs reference
    XCLIP, GAP = (-100, 150), 0.85
    YQ = [j + (GAP if j >= N_LATTICE else 0) for j in range(len(QTY))]
    ax = fig.add_subplot(gs[1])
    keep = set(F0.index)
    recs = []
    nW = len(runs_W)
    off = {'V': -0.24 if nW else 0.0}
    for i, f in enumerate(runs_W):
        off[f] = 0.0 if nW == 1 else -0.24 + 0.48 * (i + 1) / nW
    MARK, COLS = ('o', 'D', '^', 'v'), (C['adapt'], C['true'], C['beta'], C['sim'])
    mk = {f: (MARK[i % 4], COLS[i % 4]) for i, f in enumerate(runs_W)}

    def errs(f, q, pres, held):
        S = DF[(DF.folder == f) & DF.index.isin(keep)].sort_values('GE_filenumber')
        m = S[f'ref__{q}'].notna()
        if pres:
            m &= S[pres] > 0.02
        if held:
            m &= ~S.held_beta
        r = S.loc[m, f'ref__{q}'].to_numpy()
        return np.abs(P0.loc[S.index[m], q].to_numpy() - r), np.abs(P1.loc[S.index[m], q].to_numpy() - r)

    for j, (q, lbl, pres, held) in enumerate(QTY):
        yq = YQ[j]
        ch = []
        for f in runs_V:
            eb, ea = errs(f, q, pres, held)
            if len(eb) >= 3:
                ch.append(pct_change(eb, ea))
        ch = np.array(ch)
        if len(ch):
            q1, md, q3 = np.nanpercentile(ch, [25, 50, 75])
            k = int((ch < 0).sum())
            yv = yq + off['V']
            ax.plot([np.clip(q1, *XCLIP), np.clip(q3, *XCLIP)], [yv, yv], color=C['cif'], lw=1.5, solid_capstyle='butt')
            if q3 > XCLIP[1]:
                ax.plot(XCLIP[1], yv, '>', ms=3.2, color=C['cif'])
            ax.plot(np.clip(md, *XCLIP), yv, 's', ms=3.8, color=C['cif'], zorder=3)
            ax.text(XCLIP[1] + 10, yv, f'{k}/{len(ch)}', va='center', fontsize=7.2, color='#555555')
            recs.append((q, f'AM runs ({am_tag})', md, q1, q3, len(ch), k))
        for f in runs_W:
            eb, ea = errs(f, q, pres, held)
            if len(eb) < 3:
                continue
            c_ = pct_change(eb, ea)
            lo, hi = block_ci(eb, ea)
            m_, cc = mk[f]
            yw = yq + off[f]
            ax.plot([np.clip(lo, *XCLIP), np.clip(hi, *XCLIP)], [yw, yw], color=cc, lw=1.0)
            if hi > XCLIP[1]:
                ax.plot(XCLIP[1], yw, '>', ms=3.2, color=cc)
            if lo < XCLIP[0]:
                ax.plot(XCLIP[0], yw, '<', ms=3.2, color=cc)
            ax.plot(np.clip(c_, *XCLIP), yw, m_, ms=3.8, color=cc, zorder=3)
            recs.append((q, seq_label(f), c_, lo, hi, len(eb), np.nan))
    ax.axvline(0, color=C['ref'], lw=0.75, ls=(0, (3, 2)))
    ysep = N_LATTICE - 0.5 + GAP / 2
    ax.axhline(ysep, color=C['light'], lw=0.7)
    ax.set_yticks(YQ, [q[1] for q in QTY], fontsize=7.8)
    ax.set_ylim(YQ[-1] + 0.55, -0.95)
    ax.set_xlim(XCLIP[0] - 6, XCLIP[1] + 52)
    ax.set_xticks([-100, -50, 0, 50, 100, 150])
    ax.set_xlabel('Change in MAE vs. reference (%)\n← closer          further away →')
    ax.set_title('Parameters before and after adaptation', loc='left', fontweight='bold')
    hs = [Line2D([], [], color=C['cif'], lw=1.5, marker='s', ms=3.8,
                 label=f'AM runs ({am_tag}): median, IQR (closer/total)')]
    hs += [Line2D([], [], color=mk[f][1], lw=1.0, marker=mk[f][0], ms=3.8,
                  label=f'Held-out {seq_label(f)} (95% CI)') for f in runs_W]
    ax.legend(handles=hs, loc='upper center', bbox_to_anchor=(0.45, -0.18), ncol=1,
              fontsize=7.6, handlelength=1.6)
    panel(ax, 'b', dx=-55, dy=6)
    source(pd.DataFrame(recs, columns=['quantity', 'set', 'pct_change', 'low', 'high', 'n', 'n_runs_closer']),
           'fig4b_changes')
    save(fig, 'fig4_adaptation')


# fig4b_trajectories: adapted AM run vs. held-out wrought specimen
def fig4b_trajectories():
    P0, P1 = predictions(a.latents), predictions(a.predictions_adapted)
    F0 = read_reffit(a.comparison)
    runs_W = [f for f in LABEL if f in set(F0.folder) and DF.loc[DF.folder == f, 'group'].iloc[0] == 'W']
    runs_V = [f for f in LABEL if f in set(F0.folder) and DF.loc[DF.folder == f, 'group'].iloc[0] == 'V']
    if not runs_W or not runs_V:
        raise RuntimeError('missing AM or wrought run in the comparison table')

    f_am = a.traj_am if a.traj_am in runs_V else runs_V[0]
    if a.traj_run:
        if a.traj_run not in runs_W:
            raise RuntimeError(f'--traj-run {a.traj_run}: not in {runs_W}')
        f_w = a.traj_run
    else:
        f_w = max(runs_W, key=lambda r: int((F0.folder == r).sum()))
    name = 'fig4b_trajectories' + (f'_{f_w}' if a.traj_run else '')

    # (quantity_key, y_label, presence_col, err_scale_for_annotation, fmt, err_unit)
    panels = [
        ('T_K', 'Temperature (K)', None, 1.0, '.0f', ' K'),
        ('beta_a_nm', 'β-Ti64 $a$ (nm)', 'WgtFrac_2', 1000.0, '.2f', ' pm'),
        ('alpha_c_nm', 'α-Ti64 $c$ (nm)', 'WgtFrac_1', 1000.0, '.2f', ' pm'),
        ('f_alpha', 'α-Ti64\nweight fraction', None, 1.0, '.3f', ''),
    ]

    cols_spec = [
        (
            f_am,
            'a',
            f'Adapted run: unlabeled {seq_label(f_am)}',
            'Included in label-free adaptation (normal workflow)',
            C['adapt'],
        ),
        (
            f_w,
            'b',
            f'Unseen specimen: {seq_label(f_w).lower()}',
            'Excluded even from unlabeled adaptation (holdout test)',
            C['sim'],
        ),
    ]

    fig = plt.figure(figsize=(W2 * 1.06, 134 * MM))
    gs = fig.add_gridspec(len(panels), 2, width_ratios=[1.0, 1.0], hspace=0.18, wspace=0.24)
    recs = []

    for col_i, (f_code, p_let, title_main, subtitle_txt, sub_col) in enumerate(cols_spec):
        S = DF[(DF.folder == f_code) & DF.index.isin(F0.index)].sort_values('GE_filenumber')
        S = S.assign(k=np.arange(1, len(S) + 1))
        src = {
            'ref': S[[f'ref__{q}' for q in ('steel_a', 'alpha_c', 'beta_a', 'f_alpha')]].rename(columns=lambda c: c[5:]),
            'before': P0.loc[S.index].copy(),
            'after': P1.loc[S.index].copy(),
        }
        for s in src.values():
            a0 = np.nanmedian(s['steel_a'].to_numpy()[:10])
            s['T_K'] = temperature_kelvin(s['steel_a'].to_numpy(), a0)
            s['beta_a_nm'] = s['beta_a'] * 0.1
            s['alpha_c_nm'] = s['alpha_c'] * 0.1

        ax_top = None
        for r, (q, ylab, pres, err_sc, fm_str, unit) in enumerate(panels):
            ax = fig.add_subplot(gs[r, col_i], sharex=ax_top)
            ax_top = ax_top or ax
            ok = pd.Series(np.isfinite(src['ref'][q].to_numpy()), index=S.index)
            if pres:
                ok &= S[pres] > 0.02
            h = S.held_beta if q == 'beta_a_nm' else pd.Series(False, index=S.index)

            ax.plot(S.k[ok], src['before'][q][ok], 'o', ms=1.9, mew=0, color=C['sim'], alpha=0.68,
                    label='Before adaptation', zorder=2)
            ax.plot(S.k[ok], src['after'][q][ok], 'o', ms=2.0, mew=0, color=C['adapt'], alpha=0.90,
                    label='After adaptation', zorder=3)
            ax.plot(S.k, src['ref'][q].where(ok & ~h), color=C['ref'], lw=1.15,
                    label='Reference (Rietveld)', zorder=4)
            if (ok & h).any():
                ax.plot(S.k, src['ref'][q].where(ok & h), color=C['cif'], lw=1.1, ls=(0, (3.5, 2)),
                        label='Held fixed in reference', zorder=4)

            sel = ok & ~h
            mb = (src['before'][q][sel] - src['ref'][q][sel]).abs().mean() * err_sc
            ma = (src['after'][q][sel] - src['ref'][q][sel]).abs().mean() * err_sc
            ax.text(0.985, 0.94, f'MAE: {mb:{fm_str}} → {ma:{fm_str}}{unit}',
                    transform=ax.transAxes, ha='right', va='top', fontsize=7.5, color='#1F2933',
                    bbox=dict(boxstyle='round,pad=0.14', facecolor='white', edgecolor='none', alpha=0.86))

            if q == 'f_alpha':
                ax.set_ylim(-0.06, 1.24)
                ax.set_yticks([0.0, 0.5, 1.0])
            else:
                vals_all = np.r_[src['ref'][q][ok], src['before'][q][ok], src['after'][q][ok]]
                lo, hi = np.nanpercentile(vals_all, [0.5, 99.8])
                hi = max(hi, float(np.nanmax(src['ref'][q][ok])))
                sp = (hi - lo) or 1.0
                ax.set_ylim(lo - 0.14 * sp, hi + 0.34 * sp)

            ax.set_xlim(0, len(S) * 1.03)
            if col_i == 0:
                ax.set_ylabel(ylab)
            if r < len(panels) - 1:
                ax.tick_params(labelbottom=False)
            else:
                ax.set_xlabel('Frame (acquisition order)')

            recs.append((seq_label(f_code), q, int(sel.sum()), mb, ma, unit.strip()))

        ax_top.text(-0.15 if col_i == 0 else -0.12, 1.27, f'({p_let})', transform=ax_top.transAxes,
                    fontsize=10.0, fontweight='bold', ha='left', va='bottom', color='#111111', clip_on=False)
        ax_top.text(0.0, 1.27, title_main, transform=ax_top.transAxes,
                    fontsize=8.8, fontweight='bold', ha='left', va='bottom', color='#111111')
        ax_top.text(0.0, 1.10, subtitle_txt, transform=ax_top.transAxes,
                    fontsize=7.7, fontweight='bold', ha='left', va='bottom', color=sub_col)

    leg_handles = [
        Line2D([], [], ls='none', marker='o', ms=4.5, color=C['sim'], label='Before adaptation'),
        Line2D([], [], ls='none', marker='o', ms=4.5, color=C['adapt'], label='After adaptation'),
        Line2D([], [], color=C['ref'], lw=1.4, label='Reference (Rietveld)'),
        Line2D([], [], color=C['cif'], lw=1.2, ls=(0, (3.5, 2)), label='Held fixed in reference'),
    ]
    fig.legend(handles=leg_handles, loc='upper center', bbox_to_anchor=(0.51, 1.035), ncol=4,
               fontsize=7.8, handletextpad=0.35, columnspacing=1.3)

    source(pd.DataFrame(recs, columns=['run', 'quantity', 'n_frames', 'mae_before', 'mae_after', 'unit']), name)
    NOTES.append(
        f'fig4b_trajectories: two-panel comparison of adapted-on unlabeled {seq_label(f_am)} vs unseen {seq_label(f_w)}; '
        f'T in K (Eq. 2 + 273.15), lattice parameters in nm (MAE in pm).'
    )
    save(fig, name)


# fig5_refinement_starts: Rietveld initialization from CIFs vs. encoder
def fig5_refinement_starts():
    d = Path(a.init_dir)
    Rt = pd.read_csv(d / 'init_test.csv')
    TR = np.load(d / 'init_test_traces.npz')
    steps = TR['cif'].shape[1]
    Rt['group'] = DF.loc[Rt['row'], 'group'].to_numpy()
    arms = [('cif', 'CIF start', C['cif']), ('encoder', 'Encoder start', C['sim'])]

    fig = plt.figure(figsize=(W2, 84 * MM))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.62, 1.0], wspace=0.46)

    # (a) Convergence curves over 300 Adam steps
    ax = fig.add_subplot(gs[0])
    x = np.arange(steps)
    srcd, ends = {'step': x}, []
    for arm, lbl, col in arms:
        M = np.where(np.isfinite(TR[arm]), TR[arm], np.nan)
        q1, md, q3 = np.nanpercentile(M, [25, 50, 75], axis=0)
        ax.fill_between(x, q1, q3, color=col, alpha=0.18, lw=0)
        ax.plot(x, md, color=col, lw=1.6)
        ends.append([np.log10(md[-1]), lbl, col])
        srcd.update({f'{arm}_median': md, f'{arm}_q25': q1, f'{arm}_q75': q3})
    ends.sort()
    for i in range(1, len(ends)):
        ends[i][0] = max(ends[i][0], ends[i - 1][0] + 0.065)
    for y_, lbl, col in ends:
        ax.text(steps + 4, 10 ** y_, lbl, va='center', ha='left', fontsize=8.0, fontweight='bold', color=col)

    g = Rt['rwp_rietveld_values'].median()
    ax.axhline(g, color=C['ref'], lw=0.9, ls=(0, (4, 2)))
    ax.text(steps - 4, g * 1.03, 'Reference (Rietveld)', ha='right', va='bottom', fontsize=7.6, color=C['ref'])
    ax.set_yscale('log')
    yt = [v for v in (0.10, 0.15, 0.20, 0.30, 0.50) if ax.get_ylim()[0] <= v <= ax.get_ylim()[1]]
    ax.set_yticks(yt, [f'{v:.2f}' for v in yt])
    ax.yaxis.set_minor_formatter(mpl.ticker.NullFormatter())
    ax.set_xlim(0, steps * 1.28)
    ax.set_xlabel('Refinement step')
    ax.set_ylabel(f'{RWP_SYM} (median over frames, IQR shaded)')
    ax.set_title('Per-frame refinement convergence', loc='left', fontweight='bold')
    panel(ax, 'a', dx=-38, dy=6)
    source(pd.DataFrame(srcd), 'fig5a_convergence')

    # (b) steps to convergence per run
    ax = fig.add_subplot(gs[1])
    P = Rt.groupby('folder').agg(
        n=('row', 'size'),
        cif=('cif__steps_to_within_2pct_of_best', 'median'),
        enc=('encoder__steps_to_within_2pct_of_best', 'median'),
        group=('group', 'first'),
    )
    P = P[P.n >= 5]
    for _, r in P.iterrows():
        col_r = C['sim'] if r.group == 'W' else C['cif']
        lw_r = 1.15 if r.group == 'W' else 0.85
        ax.plot([0, 1], [r.cif, r.enc], color=col_r, lw=lw_r, alpha=0.85,
                marker='o', ms=3.6, mfc='white', mew=0.9, zorder=3 if r.group == 'W' else 2)
    for xi, v in ((0, P.cif.median()), (1, P.enc.median())):
        ax.plot([xi - 0.14, xi + 0.14], [v, v], color=C['ref'], lw=2.2, zorder=5)
        ax.text(xi + (-0.18 if xi == 0 else 0.18), v, f'{v:.0f}',
                ha='right' if xi == 0 else 'left', va='center', fontsize=8.2, fontweight='bold', color=C['ref'])

    dd = P.enc - P.cif
    k_, n_ = int((dd < 0).sum()), int((dd != 0).sum())
    title_b = f'Faster in all {n_} runs' if k_ == n_ else f'Faster in {k_} of {n_} runs'
    ax.set_title(title_b, loc='left', fontweight='bold')
    ax.set_xticks([0, 1], ['CIF start', 'Encoder start'])
    ax.set_xlim(-0.48, 1.48)
    ax.set_ylim(0, steps)
    ax.set_ylabel(f'Steps to within 2% of best {RWP_SYM}\n(median per run)')
    ax.legend(
        handles=[
            Line2D([], [], color=C['cif'], lw=1.0, marker='o', ms=3.5, mfc='white', label='AM run'),
            Line2D([], [], color=C['sim'], lw=1.2, marker='o', ms=3.5, mfc='white', label='Wrought run'),
            Line2D([], [], color=C['ref'], lw=2.2, label='Median of runs'),
        ],
        loc='upper right', fontsize=7.6, handlelength=1.4, borderaxespad=0.1,
    )
    panel(ax, 'b', dx=-46, dy=6)
    source(P.reset_index().assign(label=lambda t: t.folder.map(seq_label)), 'fig5b_per_run')
    NOTES.append(
        f'fig5_refinement_starts: n = {len(Rt)} frames across {len(P)} runs; median steps to within 2% of best R_wp: '
        f'{P.cif.median():.0f} (CIF start) vs {P.enc.median():.0f} (Encoder start), faster in {k_}/{n_} runs.'
    )
    save(fig, 'fig5_refinement_starts')


# fig6_fits: experimental diffractogram fits before and after adaptation
def model_fits(rows):
    import copy, torch
    from xrd_model import LitXRDEncoder
    from xrd_data import XRDDataModule
    from xrd_forward import profile_weights, Batched2ThetaForward
    from xrd_decoder_model import INSTRUMENT_081723
    from bkg_fit import cheb_basis_2theta, fit_scale_bkg, peaks_only, rwp as rwp_of

    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    d = np.load(a.npz)
    dm = XRDDataModule(a.cache, batch_size=128, num_workers=0, noise=False)
    dm.setup()
    base = LitXRDEncoder.load_from_checkpoint(
        find_ckpt(), map_location=dev, tth_grid=dm.tth, scalar_mu=dm.mu,
        scalar_sd=dm.sd, recon_weight=0.5, strict=False
    ).to(dev).eval()
    adapted = copy.deepcopy(base)
    adapted.net.load_state_dict(torch.load(a.adapted, map_location=dev))
    adapted.eval()
    FM = Batched2ThetaForward(instrument=INSTRUMENT_081723, size_mx=0.0, mustrain_mx=0.0).to(dev)
    basis = cheb_basis_2theta(FM.two_theta).to(dev)
    zcol = 'zero_shift_fitted_rietveld_values_their_instrument'
    ZERO = float(read_reffit(a.comparison)[zcol].median())
    tth = d['tth']
    win = torch.tensor((tth >= a.window[0]) & (tth <= a.window[1]), dtype=torch.float64, device=dev)
    x = torch.tensor(d['I'][rows], dtype=torch.float32).unsqueeze(1).to(dev)
    yo = x.squeeze(1).double()
    w = profile_weights(yo, esd=torch.tensor(d['sigma'][rows], dtype=torch.float64, device=dev).clamp(min=1e-12)) * win
    pins = {
        'zero_shift': ZERO,
        **{f'{p}__b_iso': 8 * math.pi ** 2 * 0.01 for p in PH},
        **{f'{p}__crystallite_size': 1.0e4 for p in PH},
    }
    out = {}
    with torch.no_grad():
        for tag, m in (('before', base), ('after', adapted)):
            p_sc, logits = m(x, None)
            lat = m.to_latent_dict(p_sc, logits)
            lat = {k: (torch.full_like(v, pins[k]) if k in pins else v) for k, v in lat.items()}
            yp, _ = fit_scale_bkg(peaks_only(FM, lat), yo, w, basis)
            out[tag] = (yp.cpu().numpy(), rwp_of(yp, yo, w).cpu().numpy())
    return tth, d['I'][rows], d['sigma'][rows], out


def fig6_fits():
    col = f'rwp_encoder_rietveld_parameter_set_their_instrument{WIN}'
    F1 = read_reffit(a.comparison_adapted)
    F0 = read_reffit(a.comparison)
    g = DF.loc[F1.index, 'group']
    am = a.fit_am if a.fit_am is not None else int((F1[g == 'V'][col] - F1[g == 'V'][col].median()).abs().idxmin())
    ho = a.fit_heldout if a.fit_heldout is not None else int(F1[g == 'W'][col].idxmax())
    tth, Y, SIG, fits = model_fits([am, ho])
    m = (tth >= a.window[0]) & (tth <= a.window[1])
    cases = [
        (am, 'Adapted on: unlabeled AM diffractogram (median adapted fit)'),
        (ho, 'Held out: unseen wrought diffractogram (worst adapted fit)'),
    ]

    fig = plt.figure(figsize=(W2 * 1.02, 146 * MM))
    outer = fig.add_gridspec(2, 2, hspace=0.48, wspace=0.14)
    recs = []
    for r, (gidx, role) in enumerate(cases):
        row = DF.loc[gidx]
        yobs, sig = Y[r][m], SIG[r][m]
        t = tth[m]
        ymax = float(yobs.max())
        tk = bragg_2theta({'steel_a': row.a_0, 'alpha_a': row.a_1, 'alpha_c': row.c_1, 'beta_a': row.a_2})
        shown = [p for k, p in enumerate(PH) if row[f'WgtFrac_{k}'] > 0.02]
        rv = float(F0.loc[gidx, f'rwp_rietveld_values_their_instrument{WIN}'])
        cols = [
            (fits['before'][0][r][m], float(fits['before'][1][r]), 'Encoder before adaptation', C['sim']),
            (fits['after'][0][r][m], float(fits['after'][1][r]), 'Encoder after adaptation', C['adapt']),
        ]
        base = min(float(yobs.min()), min(float(c[0].min()) for c in cols))
        tick0 = base - 0.065 * ymax
        bottom = tick0 - (len(shown) - 0.25) * 0.075 * ymax
        dmax = max(np.nanmax(np.abs((yobs - c[0]) / np.clip(sig, 1e-12, None))) for c in cols)
        S_ = DF[DF.folder == row.folder].sort_values('GE_filenumber')
        kk = int(np.where(S_.index.to_numpy() == gidx)[0][0]) + 1
        t_kelvin = f' · {row.Temp_ss_riet + K_OFFSET:.0f} K' if np.isfinite(row.Temp_ss_riet) else ''
        flabel = f'{seq_label(row.folder)} · frame {kk} of {len(S_)}{t_kelvin}'

        for c, (yc, rw, lbl, colr) in enumerate(cols):
            inner = outer[r, c].subgridspec(2, 1, height_ratios=[3.1, 1.05], hspace=0.04)
            ax = fig.add_subplot(inner[0])
            ax2 = fig.add_subplot(inner[1], sharex=ax)

            ax.plot(t, yobs, 'o', ms=1.2, mew=0, color=C['ref'], zorder=2)
            ax.plot(t, yc, color=colr, lw=0.95, zorder=3)
            for i, p in enumerate(shown):
                xt = np.array([v for v in tk[p] if t[0] <= v <= t[-1]])
                ax.plot(xt, np.full_like(xt, tick0 - i * 0.075 * ymax), '|', ms=4.0, mew=0.85, color=C[p])

            ax.set_ylim(bottom, 1.12 * ymax)
            ax.set_xlim(t[0], t[-1])
            ax.set_yticks([])
            ax.spines['left'].set_visible(False)
            ax.tick_params(labelbottom=False)
            ax.text(0.99, 0.96, f'{RWP_SYM} = {rw:.3f}\nReference = {rv:.3f}',
                    transform=ax.transAxes, ha='right', va='top', fontsize=8.0, linespacing=1.28,
                    color='#111111')
            ax.set_title(lbl, loc='left', fontsize=8.4, fontweight='bold', color=colr)

            if c == 0:
                ax.text(0.0, 1.32, role, transform=ax.transAxes, fontsize=9.0, fontweight='bold',
                        ha='left', va='bottom', color='#111111')
                ax.text(0.0, 1.18, flabel, transform=ax.transAxes, fontsize=8.2,
                        ha='left', va='bottom', color='#444444')
                panel(ax, 'ab'[r], dx=-22, dy=34)
                ax.set_ylabel('Intensity\n(normalized)', labelpad=6)

            ax2.axhline(0, color=C['light'], lw=0.7)
            ax2.plot(t, (yobs - yc) / np.clip(sig, 1e-12, None), color=colr, lw=0.55)
            ax2.set_ylim(-dmax * 1.12, dmax * 1.12)
            ax2.yaxis.set_major_locator(mpl.ticker.MaxNLocator(nbins=2, symmetric=True))
            if c == 0:
                ax2.set_ylabel('Δ/σ')
            else:
                ax2.tick_params(labelleft=False)
            if r == 1:
                ax2.set_xlabel(TTH_LBL)
            else:
                ax2.tick_params(labelbottom=False)
            recs.append((role, flabel, lbl, rw, rv))

    leg_handles = [
        Line2D([], [], ls='none', marker='o', ms=3.5, color=C['ref'], label='Observed'),
        Line2D([], [], color=C['sim'], lw=1.3, label='Before adaptation'),
        Line2D([], [], color=C['adapt'], lw=1.3, label='After adaptation'),
        Line2D([], [], ls='none', marker='|', ms=7, mew=1.2, color=C['steel'], label=PH_LBL['steel']),
        Line2D([], [], ls='none', marker='|', ms=7, mew=1.2, color=C['alpha'], label=PH_LBL['alpha']),
        Line2D([], [], ls='none', marker='|', ms=7, mew=1.2, color=C['beta'], label=PH_LBL['beta']),
    ]
    fig.legend(handles=leg_handles, loc='upper center', bbox_to_anchor=(0.5, 0.015), ncol=6,
               fontsize=8.0, handlelength=1.5, columnspacing=1.2)
    source(pd.DataFrame(recs, columns=['role', 'frame', 'model', 'Rwp', 'Rwp_rietveld_values']), 'fig6_fits')
    NOTES.append('fig6_fits: experimental diffractogram fits before and after label-free adaptation (SI K & dimensionless R_wp).')
    save(fig, 'fig6_fits')


JOBS = [
    ('graphical_abstract', graphical_abstract, [], 'none'),
    ('fig1_architecture', fig1_architecture, [a.cache, a.npz], 'training cache, checkpoint, and real patterns'),
    ('fig_test_fit', fig_test_fit, [a.cache], 'training cache and checkpoint'),
    ('fig2_decomposition', fig2_decomposition, [a.comparison, a.latents, a.npz],
     'compare_with_rietveld.py output and averaged patterns'),
    ('fig4_adaptation', fig4_adaptation, [a.latents, a.comparison, a.comparison_adapted, a.predictions_adapted],
     'compare_with_rietveld.py for both encoders'),
    ('fig4b_trajectories', fig4b_trajectories, [a.latents, a.comparison, a.predictions_adapted],
     'adapted encoder predictions'),
    ('fig5_refinement_starts', fig5_refinement_starts, [a.latents, Path(a.init_dir) / 'init_test.csv'],
     'init_test.py output and real latents table'),
    ('fig6_fits', fig6_fits, [a.latents, a.comparison, a.comparison_adapted, a.adapted, a.npz],
     'adapted weights and compare_with_rietveld.py outputs'),
]

for name, fn, need, what in JOBS:
    if a.only and name not in a.only:
        continue
    print(name)
    missing = [str(p) for p in need if not Path(p).exists()]
    if missing:
        print(f'  skipped: needs {what} ({missing[0]})')
        continue
    try:
        fn()
    except Exception as e:
        print(f'  !! {name} failed: {type(e).__name__}: {e}')
        if a.debug:
            raise

if NOTES and not a.only:
    (OUT / 'figure_notes.txt').write_text(
        'Statistics and provenance for each figure.\n\n' + '\n\n'.join(NOTES) + '\n'
    )
print(f'\nnotes -> {OUT}/figure_notes.txt   labels -> {OUT}/figure_labels.csv')
