#!/usr/bin/env python3
"""
ablation_background.py -- Supplementary Table 1 background-treatment ablation.

Compares closed-form weighted-least-squares solving of scale + 7 Chebyshev background
terms ('solved', used throughout the paper) against evaluating the encoder's own
predicted background coefficients with weighted scale ('pred'), unweighted training
scale ('pred_train'), or no background ('no_bkg') on identical physical parameters.

Evaluates two datasets:
  - synthetic: held-out simulated test set with per-pattern noise-model weights over
    the full 3-13 deg grid (conditions of Fig. 5).
  - real: experimental frames for the simulation-trained and adapted encoders under
    matched reference conditions (--conditions rietveld, 3.0-11.05 deg, 1/sigma^2
    weights, Figs. 6-8) or with all 27 encoder outputs free (--conditions free).

Writes results/ablation_background/{synthetic_per_frame.csv, real_<conditions>_per_frame.csv,
summary.txt, si_table.tex}.

Usage:
    python src/ablation_background.py
    python src/ablation_background.py --parts real --conditions free
    python src/ablation_background.py --parts synthetic --max-test 1000
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import paths
from bkg_fit import cheb_basis_2theta, fit_scale_bkg, peaks_only, rwp as rwp_of
from xrd_data import XRDDataModule
from xrd_decoder_model import INSTRUMENT_081723
from xrd_forward import Batched2ThetaForward, profile_weights
from xrd_model import LitXRDEncoder
from xrd_targets import PHASES

ap = argparse.ArgumentParser(description='R_wp with solved vs predicted background')
ap.add_argument('--parts', nargs='+', choices=('synthetic', 'real'), default=['synthetic', 'real'])
ap.add_argument('--conditions', choices=('rietveld', 'free'), default='rietveld')
ap.add_argument('--ckpt', default=None, help='default: newest checkpoint of xrd_encoder_decoder_2theta')
ap.add_argument('--adapted', default=str(paths.ADAPT_VW / 'adapt_vw_fixrietveld_pure.pt'),
                help="adapted encoder weights; 'none' to skip")
ap.add_argument('--zero', default='auto',
                help="--conditions rietveld: zero shift (deg); 'auto' = median from compare_with_rietveld.py")
ap.add_argument('--window', type=float, nargs=2, default=(3.0, 11.05))
ap.add_argument('--min-frames', type=int, default=20, help='runs with fewer frames are left out (as in the figures)')
ap.add_argument('--max-test', type=int, default=0, help='synthetic: score only the first N test patterns (0 = all)')
ap.add_argument('--batch', type=int, default=128)
ap.add_argument('--npz', default=str(paths.REAL_NPZ))
ap.add_argument('--latents', default=str(paths.REAL_LATENTS))
ap.add_argument('--comparison', default=str(paths.COMPARISON_SIM))
ap.add_argument('--cache', default=str(paths.CACHE))
ap.add_argument('--out', default=str(paths.RESULTS / 'ablation_background'))
a = ap.parse_args()

OUT = Path(a.out)
OUT.mkdir(parents=True, exist_ok=True)
DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
B_CIF = 8 * math.pi ** 2 * 0.01        # U_iso 0.01 in all three CIFs
SIZE_REF = 1.0e4                       # Angstrom: the refinement held size at 1 um
ARMS = ('solved', 'pred', 'pred_train', 'no_bkg')
SUMMARY: list[str] = []
TABLE: list[tuple] = []                # (setting, n, median solved, median pred)


def log(s=''):
    print(s, flush=True)
    SUMMARY.append(s)


@torch.no_grad()
def score(fm, lat, yo, w, basis):
    """Score all four background treatments on one batch (B, M) in float64."""
    pk = peaks_only(fm, lat)
    shape = fm(lat)['intensity'].double()
    b_pred = shape - pk

    y_solved, coef = fit_scale_bkg(pk, yo, w, basis)
    s_w = (w * shape * yo).sum(1, keepdim=True) / (w * shape ** 2).sum(1, keepdim=True).clamp(min=1e-300)
    s_u = (shape * yo).sum(1, keepdim=True) / (shape ** 2).sum(1, keepdim=True).clamp(min=1e-300)
    s_0 = (w * pk * yo).sum(1, keepdim=True) / (w * pk ** 2).sum(1, keepdim=True).clamp(min=1e-300)

    r = {'solved': rwp_of(y_solved, yo, w),
         'pred': rwp_of(s_w * shape, yo, w),
         'pred_train': rwp_of(s_u * shape, yo, w),
         'no_bkg': rwp_of(s_0 * pk, yo, w)}
    # mean background inside the weighted window, relative to the mean observed intensity
    m = (w > 0).double()
    nrm = (m * yo).sum(1).clamp(min=1e-300)
    bkg_solved = (m * (coef[:, 1:] @ basis.T)).sum(1) / nrm
    bkg_pred = (m * (s_w * b_pred)).sum(1) / nrm
    return ({k: v.cpu().numpy() for k, v in r.items()},
            bkg_solved.cpu().numpy(), bkg_pred.cpu().numpy())


def describe(D, setting, tag=None):
    """medians, IQRs and the ordering check for one set of rows."""
    n = len(D)
    if n == 0:
        return
    q = lambda c: (D[c].median(), D[c].quantile(.25), D[c].quantile(.75))
    log(f'  {setting}  (n = {n})')
    for arm in ARMS:
        md, lo, hi = q(f'rwp_{arm}')
        log(f'    {arm:11s} median {md:.4f}  IQR [{lo:.4f}, {hi:.4f}]')
    gap = D.rwp_pred - D.rwp_solved
    viol = int((gap < -1e-9).sum())
    log(f'    pred - solved: median {gap.median():+.4f}; pred higher in {100 * (gap > 1e-9).mean():.1f}% of patterns; '
        f'ordering violations {viol}' + ('  <-- CHECK: decoder background basis != cheb_basis_2theta' if viol else ''))
    ratio = D.bkg_level_pred / D.bkg_level_solved.where(D.bkg_level_solved.abs() > 1e-12)
    log(f'    background level (mean bkg / mean obs, in the window): solved {D.bkg_level_solved.median():.3f}, '
        f'pred {D.bkg_level_pred.median():.3f}  (median ratio pred/solved {ratio.median():.2f})')
    TABLE.append((tag or setting, n, D.rwp_solved.median(), D.rwp_pred.median()))


def find_ckpt():
    if a.ckpt:
        return a.ckpt
    c = paths.latest_checkpoint('xrd_encoder_decoder_2theta')
    if c is None:
        raise SystemExit('no checkpoint found: pass --ckpt')
    return str(c)


CKPT = find_ckpt()
log(f'checkpoint   {CKPT}')


def load_encoder(dm):
    m = LitXRDEncoder.load_from_checkpoint(CKPT, map_location=DEV, tth_grid=dm.tth, scalar_mu=dm.mu,
                                           scalar_sd=dm.sd, recon_weight=0.5, strict=False).to(DEV).eval()
    return m


# simulated test set
def part_synthetic():
    log('\n=== synthetic test set (noise-model weights, full grid, corpus decoder) ===')
    ck = torch.load(CKPT, map_location='cpu', weights_only=False)
    keep = ('val_frac', 'test_frac', 'seed', 'noise', 'noise_counts_lo', 'noise_counts_hi',
            'noise_gauss_lo', 'noise_gauss_hi', 'noise_corr', 'noise_corr_len')
    dmh = dict(ck.get('datamodule_hyper_parameters') or {})
    if not dmh:
        cfg = Path(CKPT).resolve().parent.parent / 'config.json'
        dmh = json.loads(cfg.read_text())
    dm = XRDDataModule(a.cache, batch_size=a.batch, num_workers=0, **{k: dmh[k] for k in keep if k in dmh})
    dm.setup()
    mu_ck, sd_ck = ck['state_dict']['mu'].double().numpy(), ck['state_dict']['sd'].double().numpy()
    rel = max(np.max(np.abs(mu_ck - dm.mu) / np.maximum(np.abs(dm.mu), 1e-6)),
              np.max(np.abs(sd_ck - dm.sd) / np.maximum(np.abs(dm.sd), 1e-6)))
    if rel > 1e-5:
        raise SystemExit(f'standardisation stats differ from the checkpoint ({rel:.1e}): not the training cache/split')
    model = load_encoder(dm)
    fm = model.forward_model
    basis = cheb_basis_2theta(fm.two_theta).to(DEV)
    te = dm.ds_te
    n = len(te) if not a.max_test else min(a.max_test, len(te))
    rows = []
    for b0 in range(0, n, a.batch):
        it = [te[i] for i in range(b0, min(b0 + a.batch, n))]
        x = torch.stack([t['x'] for t in it]).to(DEV)
        yo = x.squeeze(1).double()
        C = torch.stack([t['noise_C'] for t in it]).to(DEV).double().unsqueeze(1)
        sg = torch.stack([t['noise_sigma'] for t in it]).to(DEV).double().unsqueeze(1)
        w = 1.0 / (yo.clamp(min=0) / C.clamp(min=1e-30) + sg ** 2).clamp(min=1e-30)   # the training weights
        y_sc = torch.stack([t['y_scalar'] for t in it]).to(DEV)
        y_sx = torch.stack([t['y_simplex'] for t in it]).to(DEV)
        with torch.no_grad():
            p_sc, logits = model(x, None)
        for src, (sc, lg) in (('encoder', (p_sc, logits)),
                              ('true_parameters', (y_sc, torch.log(y_sx.clamp(min=1e-12))))):
            r, bs, bp = score(fm, model.to_latent_dict(sc.float(), lg.float()), yo, w, basis)
            for k in range(len(it)):
                rows.append({'test_index': b0 + k, 'source': src,
                             **{f'rwp_{arm}': r[arm][k] for arm in ARMS},
                             'bkg_level_solved': bs[k], 'bkg_level_pred': bp[k]})
        if (b0 // a.batch) % 10 == 0:
            print(f'    {min(b0 + a.batch, n)}/{n}', flush=True)
    D = pd.DataFrame(rows)
    D.to_csv(OUT / 'synthetic_per_frame.csv', index=False)
    describe(D[D.source == 'encoder'], 'encoder prediction', 'Simulated test set')
    describe(D[D.source == 'true_parameters'], "true parameters ('pred' = the TRUE background)")
    TABLE.pop()                    # the true-parameter row is a check, not a table row


# experimental frames
def frames_to_score(DF):
    """Return experimental frame indices excluding single-frame reference rows and short runs."""
    rows = np.arange(len(DF))
    f = Path(a.comparison)
    if f.exists():
        import compare_with_rietveld as rf
        R = rf.rename_columns(pd.read_csv(f))
        col = 'rietveld_row_is_a_single_frame_not_the_summed_image'
        if col in R.columns:
            rows = np.sort(R.loc[~R[col].astype(bool), 'row'].to_numpy().astype(int))
    else:
        log(f'  !! {f} not found: single-frame Rietveld rows cannot be dropped, scoring every frame')
    big = DF.groupby('folder').size()
    big = set(big[big >= a.min_frames].index)
    return rows[DF.folder.iloc[rows].isin(big).to_numpy()]


def zero_shift():
    if a.zero != 'auto':
        return float(a.zero)
    f = Path(a.comparison)
    if not f.exists():
        raise SystemExit(f'{f} not found: run compare_with_rietveld.py first, or pass --zero <deg>')
    R = pd.read_csv(f)
    col = next((c for c in ('zero_shift_fitted_rietveld_values_their_instrument', 'zero_gsasinst')
                if c in R.columns), None)
    if col is None:
        import compare_with_rietveld as rf
        R, col = rf.rename_columns(R), 'zero_shift_fitted_rietveld_values_their_instrument'
    return float(R[col].median())


def part_real():
    log(f'\n=== experimental frames, conditions = {a.conditions} '
        f'(ESD weights, 2-theta {a.window[0]}-{a.window[1]} deg) ===')
    d = np.load(a.npz)
    DF = pd.read_csv(a.latents, low_memory=False)
    assert len(DF) == d['I'].shape[0], 'row-count mismatch: latents CSV vs patterns'
    DF['group'] = DF['group'].astype(str).str.upper()
    tth = d['tth'].astype(np.float64)
    rows = frames_to_score(DF)
    log(f'  {len(rows)} frames of {DF.folder.iloc[rows].nunique()} runs')

    dm = XRDDataModule(a.cache, batch_size=a.batch, num_workers=0, noise=False)
    dm.setup()
    base = load_encoder(dm)
    encoders = {'simulation_trained': base}
    if a.adapted.lower() != 'none':
        if Path(a.adapted).exists():
            import copy
            ad = copy.deepcopy(base)
            ad.net.load_state_dict(torch.load(a.adapted, map_location=DEV))
            encoders['adapted'] = ad.eval()
        else:
            log(f'  !! {a.adapted} not found: adapted encoder skipped')

    if a.conditions == 'rietveld':
        FM = Batched2ThetaForward(instrument=INSTRUMENT_081723, size_mx=0.0, mustrain_mx=0.0).to(DEV)
        Z = zero_shift()
        pins = {'zero_shift': Z, **{f'{p}__b_iso': B_CIF for p in PHASES},
                **{f'{p}__crystallite_size': SIZE_REF for p in PHASES}}
        log(f'  their instrument, Gaussian size; pinned: zero shift {Z:+.5f} deg, U_iso 0.01, size 1 um')
    else:
        FM, pins = base.forward_model, {}
        log('  our instrument; all 27 encoder outputs reach the decoder')
    assert np.abs(FM.two_theta.cpu().numpy() - tth).max() < 1e-9, 'decoder grid != pattern grid'
    basis = cheb_basis_2theta(FM.two_theta).to(DEV)
    win = torch.tensor((tth >= a.window[0]) & (tth <= a.window[1]), dtype=torch.float64, device=DEV)

    out = []
    for name, m in encoders.items():
        for b0 in range(0, len(rows), a.batch):
            idx = rows[b0:b0 + a.batch]
            x = torch.tensor(d['I'][idx], dtype=torch.float32, device=DEV).unsqueeze(1)
            yo = x.squeeze(1).double()
            sig = torch.tensor(d['sigma'][idx], dtype=torch.float64, device=DEV).clamp(min=1e-12)
            w = profile_weights(yo, esd=sig) * win
            with torch.no_grad():
                p_sc, logits = m(x, None)
                lat = m.to_latent_dict(p_sc, logits)
            lat = {k: (torch.full_like(v, pins[k]) if k in pins else v) for k, v in lat.items()}
            r, bs, bp = score(FM, lat, yo, w, basis)
            for k, i in enumerate(idx):
                out.append({'row': int(i), 'folder': DF.folder.iloc[i], 'group': DF.group.iloc[i],
                            'GE_filenumber': DF.GE_filenumber.iloc[i], 'encoder': name,
                            **{f'rwp_{arm}': r[arm][k] for arm in ARMS},
                            'bkg_level_solved': bs[k], 'bkg_level_pred': bp[k]})
        log(f'  scored: {name}')
    D = pd.DataFrame(out)
    D.to_csv(OUT / f'real_{a.conditions}_per_frame.csv', index=False)
    for name in encoders:
        E = D[D.encoder == name]
        nice = name.replace('_', '-')
        describe(E[E.group == 'V'], f'{name}, AM runs', f'AM runs, {nice} encoder')
        describe(E[E.group == 'W'], f'{name}, wrought runs', f'Wrought runs, {nice} encoder')
    per_run = (D.groupby(['encoder', 'folder'])[[f'rwp_{x}' for x in ARMS]].median()
               .reset_index())
    per_run.to_csv(OUT / f'real_{a.conditions}_per_run.csv', index=False)


if 'synthetic' in a.parts:
    part_synthetic()
if 'real' in a.parts:
    part_real()

(OUT / 'summary.txt').write_text('\n'.join(SUMMARY) + '\n')
tex = [r'\begin{table}[h!]', r'\centering',
       r'\caption{Median \(R_\text{wp}\) with scale and background solved by weighted least squares '
       "(as throughout the paper) and with the encoder's own predicted background (scale solved). "
       + ('Experimental \\dg{}s under the conditions of the reference refinement.' if 'real' in a.parts
          and a.conditions == 'rietveld' else '') + r'}',
       r'\label{tab:bkg-ablation}', r'\begin{tabular}{lrcc}', r'\toprule',
       r' & \(n\) & Background solved & Encoder background \\', r'\midrule']
tex += [f'{s} & {n:,} & {rs:.3f} & {rp:.3f} \\\\' for s, n, rs, rp in TABLE]
tex += [r'\bottomrule', r'\end{tabular}', r'\end{table}']
(OUT / 'si_table.tex').write_text('\n'.join(tex) + '\n')
log(f'\nwrote {OUT}/summary.txt, si_table.tex and the per-frame CSVs')