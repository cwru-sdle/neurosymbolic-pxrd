#!/usr/bin/env python3
"""
check_bkg_prior.py -- measure the background of azimuthally integrated real patterns
in the sampling prior's units, and compare with PRIOR['bkg_frac'] / PRIOR['bkg_c'].

    python checks/check_bkg_prior.py                 # 1500 random frames
    python checks/check_bkg_prior.py --n 0           # every frame

Inputs (paths.py defaults): data/real/real_patterns_2theta.npz + real_meta_2theta.csv.
Outputs: results/bkg_prior/bkg_fit_frames.csv (one row per frame) and
         data/reference/background_ranges_2theta.json (suggested prior bounds).

HOW
Each frame is fitted with the decoder at the reference Rietveld parameters
(Whitney et al., 2025): cells, microstrain, phase scales, Uiso 0.01, size 1 um,
with the run's frozen position calibration on the pyFAI axis (zero, lambda_eff).
The pattern is LINEAR in everything that is left free:
    y = sum_p a_p * peaks_p  +  sum_p sum_LN b_pLN * dpeaks_p/dC_LN  +  sum_j c_j T_j
(the cylindrical SH texture factor is 1 + sum_LN C_LN K_LN(hkl), so the texture
coefficients enter linearly once multiplied by the phase scale), so one weighted
least-squares solve per frame (1/sigma^2) gives phase scales, texture and the
7 chebyschev-1 coefficients together. The fitted background is then converted to
the simulator's convention, ycalc = S * [sum_p f_p peaks_p + bkg_frac*5000*cheb(1, r1..r6)]:
    S = sum_p a_p,   bkg_frac = c_0 / (5000 S),   r_i = c_i / c_0.

Checked on GSAS-II simulations, where the true values are known: see --selftest.
"""
from __future__ import annotations

import sys as _sys, pathlib as _pl
_sys.path.insert(0, str(_pl.Path(__file__).resolve().parent.parent / 'src'))   # run from anywhere

import argparse
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import paths
from xrd_targets import TTH_GRID, SH_TERMS, PHASES, N_BKG_COEFFS
from xrd_forward import Batched2ThetaForward, cheb_basis_2theta
from ti64_sampling_prior import PRIOR

torch.set_grad_enabled(False)

# Frozen per-run position calibration on the pyFAI axis (zero in deg, lambda_eff in A),
# fitted on the initial frames of each run.
CAL = {
    'V3-4_insitu': (-0.004762, 0.184166), 'V3-6_insitu': (-0.002448, 0.184132),
    'V4-4_insitu': (-0.000572, 0.184059), 'V5-1_insitu': (-0.006594, 0.184215),
    'V5-5_insitu': (-0.003443, 0.184150), 'V5-7_insitu': (0.000343, 0.184048),
    'V5-8_insitu': (-0.004323, 0.184191), 'V7-2_insitu': (-0.003475, 0.184145),
    'V7-3_insitu': (-0.006604, 0.184254), 'V7-4_insitu': (-0.002566, 0.184142),
    'V7-8_insitu': (0.000526, 0.184025), 'W1-2_insitu': (-0.003215, 0.184129),
    'W1-3_insitu': (-0.001966, 0.184104), 'v7-1_insitu': (-0.005035, 0.184197),
}
CAL_DEFAULT = (-0.003329, 0.184143)                  # median over runs
NOMINAL = {'a_0': 3.6, 'a_1': 2.9214, 'c_1': 4.6624, 'a_2': 3.19}
B_CIF = 8 * math.pi ** 2 * 0.01
KEYS = ['bkg_frac'] + [f'bkg_c{i}_frac' for i in range(1, N_BKG_COEFFS)]


def label_latents(meta: pd.DataFrame, use_cal=True):
    """Per-frame decoder inputs from the label columns (NaN -> run median -> nominal)."""
    m = meta.copy()
    for c, v in NOMINAL.items():
        m[c] = m[c].fillna(m.groupby('folder')[c].transform('median')).fillna(v)
    for j in range(3):
        c = f'Mustrain_{j}'
        m[c] = m[c].fillna(m.groupby('folder')[c].transform('median')).fillna(5000.0) if c in m else 5000.0
        s = f'Size_{j}'
        m[s] = m[s].where(m[s] > 0).fillna(1.0) if s in m else 1.0
    cal = np.array([CAL.get(f, CAL_DEFAULT) if use_cal else (0.0, PRIOR['wavelength_cal'])
                    for f in m['folder']])
    return m, cal


def design(fm, m, cal, idx):
    """(B, M, 9) peak columns for frames idx: per phase the base pattern and one
    column per SH term (pattern at C_LN = 1 minus base)."""
    rows = []          # (frame, phase, sh_key or None)
    for b in range(len(idx)):
        for p in PHASES:
            rows.append((b, p, None))
            for L, N in SH_TERMS[p]:
                rows.append((b, p, f'{p}__C({L},{N})'))
    R = len(rows)
    t = lambda v: torch.as_tensor(np.asarray(v, float), dtype=torch.float64)
    mm = m.iloc[idx]
    fr = np.array([r[0] for r in rows])
    lat = {
        'steel__lat_a': t(mm['a_0'].values[fr]), 'alpha__lat_a': t(mm['a_1'].values[fr]),
        'alpha__lat_c': t(mm['c_1'].values[fr]), 'beta__lat_a': t(mm['a_2'].values[fr]),
        'zero_shift': t(cal[idx, 0][fr]), 'wavelength': t(cal[idx, 1][fr]),
        'scale_factor': torch.ones(R, dtype=torch.float64),
    }
    for j, p in enumerate(PHASES):
        lat[f'{p}__microstrain'] = t(mm[f'Mustrain_{j}'].values[fr] * 1e-6)
        lat[f'{p}__crystallite_size'] = t(mm[f'Size_{j}'].values[fr] * 1e4)
        lat[f'{p}__b_iso'] = (t(mm[f'Biso_{j}'].values[fr]) if f'Biso_{j}' in mm
                              else torch.full((R,), B_CIF, dtype=torch.float64))
        for L, N in SH_TERMS[p]:
            lat[f'{p}__C({L},{N})'] = t([1.0 if (r[1] == p and r[2] == f'{p}__C({L},{N})') else 0.0
                                         for r in rows])
    lat['phase_fractions'] = t([[1.0 if r[1] == p else 0.0 for p in PHASES] for r in rows])
    y = fm(lat)['intensity']                       # (R, M), no background
    ncol = 3 + sum(len(v) for v in SH_TERMS.values())
    y = y.reshape(len(idx), ncol, -1)
    out, k = [], 0
    for p in PHASES:                               # base, then (C=1) - base
        base = y[:, k]
        out.append(base)
        for i in range(len(SH_TERMS[p])):
            out.append(y[:, k + 1 + i] - base)
        k += 1 + len(SH_TERMS[p])
    return torch.stack(out, dim=-1)                # (B, M, 9)


def solve(A, yo, w):
    """Weighted LSQ per frame, columns equilibrated. A (B,M,K), yo,w (B,M)."""
    sw = w.clamp(min=0).sqrt()
    As = A * sw.unsqueeze(-1)
    n = As.norm(dim=1, keepdim=True).clamp(min=1e-300)
    coef = torch.linalg.lstsq(As / n, (yo * sw).unsqueeze(-1)).solution.squeeze(-1) / n.squeeze(1)
    yc = (A @ coef.unsqueeze(-1)).squeeze(-1)
    rwp = torch.sqrt((w * (yo - yc) ** 2).sum(1) / (w * yo ** 2).sum(1))
    return coef, yc, rwp


def fit_frames(I, S, m, cal, idx, batch=16, say=print):
    fm = Batched2ThetaForward()                    # CeO2 instrument, TTH_GRID, SH (8,4,4), size LGmix 1
    T = cheb_basis_2theta(fm.two_theta, N_BKG_COEFFS)          # (M, 7)
    out, t0 = [], time.time()
    for s in range(0, len(idx), batch):
        ib = idx[s:s + batch]
        P = design(fm, m, cal, ib)
        A = torch.cat([P, T.unsqueeze(0).expand(len(ib), -1, -1)], dim=-1)
        yo = torch.as_tensor(I[ib], dtype=torch.float64)
        w = 1.0 / torch.as_tensor(S[ib], dtype=torch.float64).clamp(min=1e-12) ** 2
        coef, _, rwp = solve(A, yo, w)
        npk = P.shape[-1]
        a = coef[:, [0, 4, 7]]                      # base column of each phase (3 + 2 + 1 SH terms)
        Ssum = a.clamp(min=0).sum(1)
        c = coef[:, npk:]
        for b, j in enumerate(ib):
            r = {'row': int(j), 'folder': m['folder'].iloc[j], 'rwp_fit': float(rwp[b]),
                 'scale_S': float(Ssum[b]), 'bkg_frac': float(c[b, 0] / (5000.0 * Ssum[b])),
                 **{f'bkg_c{i}_frac': float(c[b, i] / c[b, 0]) for i in range(1, N_BKG_COEFFS)},
                 **{f'frac_{p}': float(a[b, k].clamp(min=0) / Ssum[b]) for k, p in enumerate(PHASES)}}
            out.append(r)
        if (s // batch) % 10 == 0:
            say(f'  {min(s + batch, len(idx))}/{len(idx)} frames  ({time.time() - t0:.0f}s)')
    return pd.DataFrame(out)


def current_box():
    box = {'bkg_frac': tuple(PRIOR['bkg_frac'])}
    for i, r in enumerate(PRIOR['bkg_c'], start=1):
        box[f'bkg_c{i}_frac'] = tuple(r)
    return box


def report(F, say=print, q=(0.5, 99.5), margin=0.10):
    box = current_box()
    ok = F[(F.rwp_fit < F.rwp_fit.quantile(0.98)) & (F.bkg_frac > 0)]
    say(f'\n{len(F)} frames fitted; Rwp of the label fit: median {F.rwp_fit.median():.4f} '
        f'(5-95 %: {F.rwp_fit.quantile(.05):.4f}-{F.rwp_fit.quantile(.95):.4f}); '
        f'{len(F) - len(ok)} frames dropped (worst 2 % fits or bkg <= 0)')
    say(f'\n{"":14s}{"current prior":>22s}   {"real data: 0.5 / 5 / 50 / 95 / 99.5 %":>48s}   '
        f'{"inside":>7s}   {"suggested":>22s}')
    sugg, inside_all = {}, np.ones(len(ok), bool)
    for k in KEYS:
        v = ok[k].to_numpy()
        lo_d, hi_d = np.percentile(v, q)
        pct = np.percentile(v, [0.5, 5, 50, 95, 99.5])
        lo, hi = box[k]
        ins = (v >= lo) & (v <= hi)
        inside_all &= ins
        if k == 'bkg_frac':                         # log-uniform: margin in log space
            l, h = np.log(lo_d), np.log(hi_d)
            s_lo, s_hi = math.exp(l - margin * (h - l)), math.exp(h + margin * (h - l))
        else:
            s_lo, s_hi = lo_d - margin * (hi_d - lo_d), hi_d + margin * (hi_d - lo_d)
        sugg[k] = (float(f'{s_lo:.4g}'), float(f'{s_hi:.4g}'))
        say(f'{k:14s}{f"[{lo:+.4f}, {hi:+.4f}]":>22s}   '
            + ' '.join(f'{x:+.4f}' for x in pct).rjust(48) + f'   {ins.mean():6.1%}   '
            + f'[{sugg[k][0]:+.4f}, {sugg[k][1]:+.4f}]'.rjust(22))
    say(f'\nframes inside the current box in ALL 7 dimensions: {inside_all.mean():.1%}')
    # GSAS-II does not clip the background: a box that allows a negative background
    # somewhere on the grid would put unphysical patterns in the corpus
    T = cheb_basis_2theta(torch.as_tensor(TTH_GRID), N_BKG_COEFFS).numpy()
    rng = np.random.default_rng(0)
    for name, bx in (('current', box), ('suggested', sugg)):
        r = np.column_stack([rng.uniform(*bx[f'bkg_c{i}_frac'], 20000) for i in range(1, N_BKG_COEFFS)])
        neg = ((T[:, 0][None] + r @ T[:, 1:].T).min(1) <= 0).mean()
        say(f'{name} box: {neg:.3%} of draws have a background <= 0 somewhere on the grid')
    shape = T[:, 0][None] + ok[KEYS[1:]].to_numpy() @ T[:, 1:].T
    say(f'real fitted backgrounds: max/min over the grid median {np.median(shape.max(1) / shape.min(1)):.2f}, '
        f'{(shape.min(1) <= 0).mean():.1%} with a non-positive point')
    per_run = ok.groupby('folder').bkg_frac.median()
    say('median bkg_frac per run: ' + ', '.join(f'{f} {v:.4f}' for f, v in per_run.items()))
    return sugg


def selftest(n=12):
    """Simulated corpus with known background: recover it."""
    import glob
    from xrd_targets import extract_from_kg
    pd_ = sorted(glob.glob(str(paths.PATTERNS / 'pattern_*')))[:n]
    if not pd_:
        raise SystemExit(f'no simulated patterns under {paths.PATTERNS}')
    I, S, rows, truth = [], [], [], []
    for p in pd_:
        arr = np.load(f'{p}/pattern.npy')
        raw = extract_from_kg(json.load(open(str(p).replace('/patterns/', '/kg/') + '/kg.jsonld')))
        I.append(arr[:, 1]); S.append(np.full(len(arr), 1e-3))
        rows.append({'folder': 'sim', 'a_0': raw['lat_a_steel'], 'a_1': raw['lat_a_alpha'],
                     'c_1': raw['lat_c_alpha'], 'a_2': raw['lat_a_beta'],
                     **{f'Mustrain_{j}': raw[f'strain_{p_}'] * 1e6 for j, p_ in enumerate(PHASES)},
                     **{f'Size_{j}': raw[f'size_{p_}'] / 1e4 for j, p_ in enumerate(PHASES)},
                     **{f'Biso_{j}': raw[f'b_iso_{p_}'] for j, p_ in enumerate(PHASES)}})
        truth.append({'bkg_frac': raw['bkg_dc'] / 5000.0,
                      **{f'bkg_c{i}_frac': raw[f'bkg_c{i}_frac'] for i in range(1, N_BKG_COEFFS)},
                      'zero': raw['zero_shift'], 'b_iso': [raw[f'b_iso_{p_}'] for p_ in PHASES]})
    m = pd.DataFrame(rows)
    cal = np.array([(t['zero'], PRIOR['wavelength_cal']) for t in truth])
    F = fit_frames(np.array(I), np.array(S), m, cal, np.arange(len(m)), say=lambda *_: None)
    for k in KEYS:
        err = np.abs(F[k].to_numpy() - np.array([t[k] for t in truth]))
        print(f'  selftest {k:14s} max |error| {err.max():.2e}  (true range '
              f'{min(t[k] for t in truth):+.4f}..{max(t[k] for t in truth):+.4f})')
    print(f'  selftest Rwp of the fit: median {F.rwp_fit.median():.2e}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--npz', default=str(paths.REAL_NPZ))
    ap.add_argument('--meta', default=str(paths.REAL_META))
    ap.add_argument('--n', type=int, default=1500, help='random frames (0 = all)')
    ap.add_argument('--batch', type=int, default=16)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--no-cal', action='store_true', help='zero 0 and lambda 0.1839 for every run')
    ap.add_argument('--selftest', action='store_true', help='recover the background of simulated patterns')
    a = ap.parse_args()
    if a.selftest:
        return selftest()

    d = np.load(a.npz)
    if 'tth' not in d.files or np.abs(d['tth'] - TTH_GRID).max() > 1e-9:
        raise SystemExit(f'{a.npz} is not on TTH_GRID: run src/integrate_real.py first')
    meta = pd.read_csv(a.meta)
    assert len(meta) == len(d['I'])
    m, cal = label_latents(meta, use_cal=not a.no_cal)
    unknown = sorted(set(m.folder) - set(CAL))
    if unknown and not a.no_cal:
        print(f'no frozen calibration for {unknown}: using the median ({CAL_DEFAULT})')
    rng = np.random.default_rng(a.seed)
    idx = np.arange(len(m)) if a.n <= 0 or a.n >= len(m) else np.sort(rng.choice(len(m), a.n, replace=False))
    print(f'fitting {len(idx)} of {len(m)} frames (decoder at the labels + linear SH texture + 7 Chebyshev)')
    F = fit_frames(d['I'], d['sigma'], m, cal, idx, batch=a.batch)

    out = paths.RESULTS / 'bkg_prior'
    out.mkdir(parents=True, exist_ok=True)
    F.to_csv(out / 'bkg_fit_frames.csv', index=False)
    sugg = report(F)
    js = paths.REFERENCE / 'background_ranges_2theta.json'
    npz_path = Path(a.npz).resolve()
    proj_path = paths.PROJECT.resolve()
    src_rel = os.path.relpath(npz_path, proj_path) if npz_path.is_relative_to(proj_path) else Path(a.npz).name
    js.write_text(json.dumps({**sugg, '_source': f'check_bkg_prior.py on {src_rel}, {len(F)} frames'}, indent=2) + '\n')
    print(f'\nwrote {out / "bkg_fit_frames.csv"} and {js}')
    print('\nTo use the suggestion, set in ti64_sampling_prior.py PRIOR:')
    print(f"    bkg_frac={sugg['bkg_frac']},")
    print('    bkg_c=(' + ', '.join(str(sugg[f'bkg_c{i}_frac']) for i in range(1, N_BKG_COEFFS)) + '),')


if __name__ == '__main__':
    main()