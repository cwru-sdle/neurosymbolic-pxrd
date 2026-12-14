#!/usr/bin/env python3
"""
rescore_table.py -- recompute Table 3 (effect of the symbolic decoder during training).

1. R_wp rows (matched conditions of Fig. 6: reference instrument_prm_081723, fixed
   1 um Gaussian crystallite size and U_iso = 0.01 A^2, 3.0-11.05 deg, closed-form
   scale + 7-term Chebyshev background, 1/sigma^2 weights, per-frame zero shift):
   reads compare_with_rietveld.py per_frame.csv for both encoders (7,689 summed
   frames across 14 runs; single-frame reference rows excluded).
2. Lattice-parameter (pm) and phase scale-fraction rows: reads real_latents_2theta.csv
   for both encoders across all 7,794 experimental frames, restricting lattice errors
   and win-rate denominators to frames where the phase exceeds --present (2 wt%).

Usage:
    python src/rescore_table.py
    python src/rescore_table.py \\
        --with    results/comparison_with_rietveld/encoder_with_decoder/per_frame.csv \\
        --without results/comparison_with_rietveld/encoder_without_decoder/per_frame.csv
"""
from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import pandas as pd

import paths

COL = 'rwp_encoder_rietveld_parameter_set_their_instrument_3to11deg'
REF = 'rwp_rietveld_values_their_instrument_3to11deg'
SINGLE = 'rietveld_row_is_a_single_frame_not_the_summed_image'
KEY = ['folder', 'GE_filenumber']


def _default_with_rwp() -> str:
    p = paths.COMPARISON / 'encoder_with_decoder' / 'per_frame.csv'
    return str(p if p.exists() else paths.COMPARISON_SIM)


def _default_without_rwp() -> str:
    return str(paths.COMPARISON / 'encoder_without_decoder' / 'per_frame.csv')


def _default_without_pred() -> str:
    return str(paths.REAL_LATENTS_ENCODER_ONLY)


def cluster_boot_ci(diffs: np.ndarray, folders: np.ndarray, n_boot: int = 10000, seed: int = 0):
    """95 % CI of the mean paired difference from a cluster bootstrap over runs."""
    rng = np.random.default_rng(seed)
    runs = np.unique(folders)
    by_run = {r: diffs[folders == r] for r in runs}
    boot = np.array([np.concatenate([by_run[r] for r in rng.choice(runs, len(runs))]).mean()
                     for _ in range(n_boot)])
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return float(lo), float(hi)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--with', dest='w', default=_default_with_rwp(),
                    help='compare_with_rietveld per_frame.csv for encoder with decoder')
    ap.add_argument('--without', dest='wo', default=_default_without_rwp(),
                    help='compare_with_rietveld per_frame.csv for encoder without decoder')
    ap.add_argument('--pred-with', default=str(paths.REAL_LATENTS),
                    help='predict_real real_latents_2theta.csv for encoder with decoder')
    ap.add_argument('--pred-without', default=_default_without_pred(),
                    help='predict_real real_latents_2theta.csv for encoder without decoder')
    ap.add_argument('--present', type=float, default=0.02,
                    help='minimum weight fraction for lattice-parameter rows (default 0.02 = 2 wt%%)')
    ap.add_argument('--n-boot', type=int, default=10000)
    ap.add_argument('--min-frames', type=int, default=10,
                    help='runs with fewer frames are left out of the R_wp block (as in compare_with_rietveld)')
    a = ap.parse_args()

    W, WO = pd.read_csv(a.w), pd.read_csv(a.wo)
    W, WO = W[~W[SINGLE].astype(bool)], WO[~WO[SINGLE].astype(bool)]
    D = W[KEY + [COL, REF]].merge(WO[KEY + [COL, REF]], on=KEY, suffixes=('_with', '_without'))
    n_run = D.groupby('folder').size()
    D = D[D.folder.isin(n_run[n_run >= a.min_frames].index)]

    ref_diff = (D[f'{REF}_with'] - D[f'{REF}_without']).abs().max()
    print(f'R_wp block: {len(D)} frames, {D.folder.nunique()} runs; reference R_wp identical in both files: '
          f'{"yes" if ref_diff < 1e-9 else f"NO (max difference {ref_diff:.2e})"}')

    d_rwp = (D[f'{COL}_with'] - D[f'{COL}_without']).to_numpy()
    lo_rwp, hi_rwp = cluster_boot_ci(d_rwp, D.folder.to_numpy(), n_boot=a.n_boot, seed=0)

    print(f'\nreference values   median {D[f"{REF}_with"].median():.4f}   mean {D[f"{REF}_with"].mean():.4f}')
    print(f'with decoder       median {D[f"{COL}_with"].median():.4f}   mean {D[f"{COL}_with"].mean():.4f}')
    print(f'without decoder    median {D[f"{COL}_without"].median():.4f}   mean {D[f"{COL}_without"].mean():.4f}')
    print(f'\npaired difference (with - without): mean {d_rwp.mean():+.4f}, '
          f'95 % CI [{lo_rwp:+.4f}, {hi_rwp:+.4f}] (bootstrap over runs)')
    print(f'with decoder fits better in {(d_rwp < 0).mean():.1%} ({(d_rwp < 0).mean():.0%}) of frames')

    run_med = D.groupby('folder')[[f'{REF}_with', f'{COL}_with', f'{COL}_without']].median()
    run_med = run_med.rename(columns={f'{REF}_with': 'reference', f'{COL}_with': 'with', f'{COL}_without': 'without'})
    n_better_run_med = int((run_med['with'] < run_med['without']).sum())
    paired_run_med = D.assign(d=d_rwp).groupby('folder').d.median()
    n_better_paired_med = int((paired_run_med < 0).sum())
    print(f'with decoder fits better in {n_better_run_med} of {len(run_med)} runs by run median '
          f'({len(run_med) - n_better_run_med} runs favor without-decoder) '
          f'and in {n_better_paired_med} of {len(paired_run_med)} runs by median paired difference')
    print('\nper run, median R_wp:')
    print(run_med.assign(paired_diff_med=paired_run_med).round(4).to_string())

    if Path(a.pred_with).exists() and Path(a.pred_without).exists():
        pw = pd.read_csv(a.pred_with)
        pwo = pd.read_csv(a.pred_without)
        assert len(pw) == len(pwo) and (pw[KEY].values == pwo[KEY].values).all(), \
            'pred-with and pred-without rows do not align'
        specs = [
            ('steel: a (pm)',
             (pw.pred__steel__lat_a - pw.a_0).abs() * 100.0,
             (pwo.pred__steel__lat_a - pwo.a_0).abs() * 100.0,
             (pw.WgtFrac_0 > a.present) & pw.a_0.notna(), '.2f'),
            ('alpha: a (pm)',
             (pw.pred__alpha__lat_a - pw.a_1).abs() * 100.0,
             (pwo.pred__alpha__lat_a - pwo.a_1).abs() * 100.0,
             (pw.WgtFrac_1 > a.present) & pw.a_1.notna(), '.2f'),
            ('alpha: c (pm)',
             (pw.pred__alpha__lat_c - pw.c_1).abs() * 100.0,
             (pwo.pred__alpha__lat_c - pwo.c_1).abs() * 100.0,
             (pw.WgtFrac_1 > a.present) & pw.c_1.notna(), '.2f'),
            ('beta:  a (pm)',
             (pw.pred__beta__lat_a - pw.a_2).abs() * 100.0,
             (pwo.pred__beta__lat_a - pwo.a_2).abs() * 100.0,
             (pw.WgtFrac_2 > a.present) & pw.a_2.notna(), '.2f'),
            ('steel scale fraction',
             (pw.pred__frac_steel - pw.ScaleFrac_0).abs(),
             (pwo.pred__frac_steel - pwo.ScaleFrac_0).abs(),
             pw.ScaleFrac_0.notna(), '.3f'),
            ('alpha scale fraction',
             (pw.pred__frac_alpha - pw.ScaleFrac_1).abs(),
             (pwo.pred__frac_alpha - pwo.ScaleFrac_1).abs(),
             pw.ScaleFrac_1.notna(), '.3f'),
            ('beta  scale fraction',
             (pw.pred__frac_beta - pw.ScaleFrac_2).abs(),
             (pwo.pred__frac_beta - pwo.ScaleFrac_2).abs(),
             pw.ScaleFrac_2.notna(), '.3f'),
        ]
        print(f'\n=== Table 3 summary (present-phase mask > {a.present:.0%} wt on lattice rows) ===')
        print(f'{"Quantity":22s} {"n":>6s} {"With":>8s} {"Without":>8s} {"Delta":>9s} '
              f'{"95% CI":>20s} {"Better":>8s}')
        print(f'{"R_wp (median)":22s} {len(D):6d} {D[f"{COL}_with"].median():8.3f} '
              f'{D[f"{COL}_without"].median():8.3f} {"":>9s} {"":>20s} {"":>8s}')
        print(f'{"R_wp (mean)":22s} {len(D):6d} {D[f"{COL}_with"].mean():8.3f} '
              f'{D[f"{COL}_without"].mean():8.3f} {d_rwp.mean():+9.4f} '
              f'{f"[{lo_rwp:+.4f}, {hi_rwp:+.4f}]":>20s} {f"{(d_rwp < 0).mean():.0%}":>8s}')
        for label, ew, ewo, mask_s, fmt in specs:
            m = mask_s.to_numpy()
            ew_m = ew.to_numpy()[m]
            ewo_m = ewo.to_numpy()[m]
            diff = ew_m - ewo_m
            lo, hi = cluster_boot_ci(diff, pw.folder.to_numpy()[m], n_boot=a.n_boot, seed=0)
            better = float((diff < 0).mean())       # denominator: frames where phase is present
            s_w = format(float(ew_m.mean()), fmt)
            s_wo = format(float(ewo_m.mean()), fmt)
            s_d = format(float(diff.mean()), '+' + fmt)
            ci_str = f'[{format(lo, "+" + fmt)}, {format(hi, "+" + fmt)}]'
            print(f'{label:22s} {int(m.sum()):6d} {s_w:>8s} {s_wo:>8s} {s_d:>9s} '
                  f'{ci_str:>20s} {f"{better:.0%} ({better:.1%})":>8s}')


if __name__ == '__main__':
    main()
