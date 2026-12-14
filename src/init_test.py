#!/usr/bin/env python3
"""
init_test.py -- benchmark the simulation-trained encoder as a Rietveld initializer (Fig. 11).

Runs independent per-frame gradient refinement on R_wp through the differentiable
decoder (Adam; scale + 7 Chebyshev background terms solved in closed form at each
step) under the reference refinement conditions of Whitney et al. (2025):
  - Free parameters: 4 lattice parameters, 3 microstrains, 6 cylindrical SH texture
    coefficients, and 3 phase fractions.
  - Fixed parameters: instrument_prm_081723, 1 um Gaussian crystallite size,
    U_iso = 0.01 A^2, calibration zero shift, 3.0-11.05 deg window, 1/sigma^2 weights.

Compares two hand-free starting points on every 10th summed frame across all 14 runs:
  - cif: literature CIF unit cells (steel 3.6, alpha 2.921368 / 4.662433, beta 3.19 A),
    0.1 % microstrain, isotropic texture, equal phase fractions.
  - encoder: per-frame predictions of the simulation-trained encoder (predict_real.py).

Usage:
    python src/init_test.py
    python src/init_test.py --folders V5-7_insitu W1-2_insitu --stride 1

Writes results/init_test/{init_test.csv, init_test_traces.npz}.
"""
from __future__ import annotations

import argparse, math, time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import paths
from xrd_forward import Batched2ThetaForward, profile_weights
from xrd_decoder_model import INSTRUMENT_081723
from xrd_targets import SH_TERMS, TTH_GRID
from bkg_fit import cheb_basis_2theta, fit_scale_bkg, peaks_only, rwp as rwp_of
import compare_with_rietveld as rf

PH = ('steel', 'alpha', 'beta')
LAT = ('steel__lat_a', 'alpha__lat_a', 'alpha__lat_c', 'beta__lat_a')
MU = tuple(f'{p}__microstrain' for p in PH)
SH = tuple(f'{p}__C({L},{N})' for p in PH for (L, N) in SH_TERMS[p])
B_CIF, SIZE_REF = 8 * math.pi ** 2 * 0.01, 1.0e4
CIF_START = {'steel__lat_a': 3.6, 'alpha__lat_a': 2.921368, 'alpha__lat_c': 4.662433,
             'beta__lat_a': 3.19, **{k: 1.0e-3 for k in MU}, **{k: 0.0 for k in SH}}
LABEL_LAT = {'steel__lat_a': 'a_0', 'alpha__lat_a': 'a_1', 'alpha__lat_c': 'c_1', 'beta__lat_a': 'a_2'}

ap = argparse.ArgumentParser(description='encoder vs cold start as the initial values of a refinement')
ap.add_argument('--npz', default=str(paths.REAL_NPZ))
ap.add_argument('--latents', default=str(paths.REAL_LATENTS), help='encoder predictions (predict_real.py)')
ap.add_argument('--labels', default=str(paths.LABELS))
ap.add_argument('--zero', default='auto', help="zero shift (deg); 'auto' = median from results/comparison_with_rietveld/simulation_trained_encoder/")
ap.add_argument('--window', type=float, nargs=2, default=(3.0, 11.05))
ap.add_argument('--steps', type=int, default=300)
ap.add_argument('--stride', type=int, default=10, help='every Nth frame of each run')
ap.add_argument('--folders', nargs='*', default=None)
ap.add_argument('--batch', type=int, default=128, help='frames refined together (independently)')
ap.add_argument('--lr-lat', type=float, default=2e-4, help='log-space LR of the lattice parameters')
ap.add_argument('--lr-other', type=float, default=1e-2)
ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
ap.add_argument('--out-dir', default=str(paths.RESULTS / 'init_test'))
ap.add_argument('--out', default='init_test')
a = ap.parse_args()
dev = torch.device(a.device)
OUT = Path(a.out_dir); OUT.mkdir(parents=True, exist_ok=True)
stem = str(OUT / a.out)

d = np.load(a.npz)
assert np.abs(d['tth'] - TTH_GRID).max() < 1e-6, 'patterns not on TTH_GRID'
df = pd.read_csv(a.latents, low_memory=False)
assert len(df) == len(d['I']), 'latents CSV and npz differ in length'

if a.zero == 'auto':
    f = paths.COMPARISON_SIM
    if not f.exists():
        raise SystemExit(f'{f} not found: run compare_with_rietveld.py first, or pass --zero <deg>')
    r_ = pd.read_csv(f)
    col = next(c for c in ('zero_shift_fitted_rietveld_values_their_instrument', 'zero_gsasinst') if c in r_)
    ZERO = float(r_[col].median())
else:
    ZERO = float(a.zero)

FM = Batched2ThetaForward(instrument=INSTRUMENT_081723, size_mx=0.0, mustrain_mx=0.0).to(dev)
dec = FM.decoder
BASIS = cheb_basis_2theta(dec.two_theta_grid).to(dev)
WIN = torch.tensor((TTH_GRID >= a.window[0]) & (TTH_GRID <= a.window[1]), dtype=torch.float64, device=dev)
hexa = {'steel': False, 'alpha': True, 'beta': False}
n_hkl = {p: getattr(dec, f'_hkl_{p}').shape[0] for p in PH}

# Rietveld values per frame (same parsing as compare_with_rietveld.py)
recs = []
folders = a.folders or list(dict.fromkeys(df.folder))
for folder in folders:
    rows = df.index[df.folder == folder].to_numpy()
    if len(rows) == 0:
        continue
    lab = rf.load_labels(folder, Path(a.labels))
    cols = {k: rf.refl_columns(lab, k) for k in range(3)}
    maps = {k: rf.map_rows(getattr(dec, f'_hkl_{p}').cpu().numpy(), [c[0] for c in cols[k]], hexa[p])
            for k, p in enumerate(PH)}
    rows = rows[np.argsort(df.GE_filenumber.values[rows], kind='stable')][::a.stride]
    for i in rows:
        ge = int(df.GE_filenumber.iloc[i])
        if ge not in lab.index:
            continue
        r = lab.loc[ge]
        if r['n_label_rows'] > 1:            # single-frame refinement: not our summed image
            continue
        scale = np.array([float(r[f'Scale_{k}']) for k in range(3)])
        tex = {}
        for k, p in enumerate(PH):
            t = np.ones(n_hkl[p])
            if scale[k] / scale.sum() > 1e-6:
                for (hkl, pc, fc), j in zip(cols[k], maps[k]):
                    v = float(r[fc])
                    if np.isfinite(v) and 0 < v <= 50:
                        t[j] = v
            tex[p] = t
        recs.append(dict(row=int(i), folder=folder, GE=ge,
                         lat=[float(r[c]) for c in LABEL_LAT.values()],
                         scale=np.clip(scale, 1e-12, None), sfrac=scale / scale.sum(),
                         mu=[float(r[f'Mustrain_{k}']) * 1e-6 for k in range(3)],
                         wfrac=[float(r[f'WgtFrac_{k}']) for k in range(3)], tex=tex))
N = len(recs)
print(f'{N} frames from {len({r["folder"] for r in recs})} runs (every {a.stride}th; single-frame '
      f'Rietveld rows left out); zero shift {ZERO:+.5f} deg; window {a.window[0]}-{a.window[1]} deg; '
      f'device {dev}', flush=True)

I = torch.tensor(d['I'], dtype=torch.float64)
S = torch.tensor(d['sigma'], dtype=torch.float64)
T = lambda v: torch.tensor(np.asarray(v, np.float64), device=dev)


def fixed(n):
    out = {'zero_shift': torch.full((n,), ZERO, dtype=torch.float64, device=dev)}
    for p in PH:
        out[f'{p}__crystallite_size'] = torch.full((n,), SIZE_REF, dtype=torch.float64, device=dev)
        out[f'{p}__b_iso'] = torch.full((n,), B_CIF, dtype=torch.float64, device=dev)
    return out


def data(idx):
    rows = [recs[j]['row'] for j in idx]
    yo = I[rows].to(dev)
    w = profile_weights(yo, esd=S[rows].to(dev).clamp(min=1e-12)) * WIN
    return yo, w


def rwp_batch(lat, yo, w):
    yp, _ = fit_scale_bkg(peaks_only(FM, lat), yo, w, BASIS)
    return rwp_of(yp, yo, w)


@torch.no_grad()
def rietveld_rwp(idx):
    bt = [recs[j] for j in idx]
    lat = {k: T([r['lat'][n] for r in bt]) for n, k in enumerate(LAT)}
    lat['phase_fractions'] = T([r['scale'] for r in bt])
    for n, p in enumerate(PH):
        lat[f'{p}__microstrain'] = T([r['mu'][n] for r in bt])
        lat[f'{p}__texture_override'] = T([r['tex'][p] for r in bt])
    lat.update(fixed(len(bt)))
    yo, w = data(idx)
    return rwp_batch(lat, yo, w).cpu().numpy()


def refine(idx, start, logits0):
    """Refine the frames idx independently (batched). start: {name: (B,) array}, logits0
    (B, 3). Returns trace (B, steps), parameters at the best step, parameters at the last."""
    n = len(idx)
    yo, w = data(idx)
    th = {k: (torch.log(T(start[k]).clamp(min=1e-12)) if k in LAT + MU else T(start[k])).requires_grad_(True)
          for k in LAT + MU + SH}
    lg = T(logits0).requires_grad_(True)
    opt = torch.optim.Adam([{'params': [th[k] for k in LAT], 'lr': a.lr_lat},
                            {'params': [th[k] for k in MU + SH] + [lg], 'lr': a.lr_other}])
    fx = fixed(n)
    trace = np.full((n, a.steps), np.nan)
    best_r = torch.full((n,), float('inf'), dtype=torch.float64, device=dev)
    best = {k: th[k].detach().clone() for k in th}; best['lg'] = lg.detach().clone()
    params = [th[k] for k in th] + [lg]
    for s in range(a.steps):
        lat = {k: (torch.exp(th[k]) if k in LAT + MU else th[k]) for k in th}
        lat['phase_fractions'] = torch.softmax(lg, -1)
        lat.update(fx)
        r = rwp_batch(lat, yo, w)
        ok = torch.isfinite(r)
        rv = torch.where(ok, r, torch.full_like(r, float('inf'))).detach()
        trace[:, s] = rv.cpu().numpy()
        imp = rv < best_r
        best_r = torch.minimum(best_r, rv)
        for k in th:
            best[k][imp] = th[k].detach()[imp]
        best['lg'][imp] = lg.detach()[imp]
        opt.zero_grad(set_to_none=True)
        torch.where(ok, r, torch.zeros_like(r)).sum().backward()
        g2 = sum(p_.grad.reshape(n, -1).pow(2).sum(1) for p_ in params if p_.grad is not None)
        sc = torch.clamp(1.0 / (g2.sqrt() + 1e-12), max=1.0)          # per-frame gradient norm clip
        for p_ in params:
            if p_.grad is not None:
                p_.grad.mul_(sc.reshape([n] + [1] * (p_.grad.dim() - 1)))
        opt.step()

    def phys(st):
        out = {k: (torch.exp(st[k]) if k in LAT + MU else st[k]).cpu().numpy() for k in LAT + MU + SH}
        out['frac'] = torch.softmax(st['lg'], -1).cpu().numpy()
        return out
    last = {k: th[k].detach() for k in th}; last['lg'] = lg.detach()
    return trace, phys(best), phys(last)


def starts_from(table):
    st = {k: table[f'pred__{k}'].values[[r['row'] for r in recs]] for k in LAT + MU + SH}
    fr = table[['pred__frac_steel', 'pred__frac_alpha', 'pred__frac_beta']].values[[r['row'] for r in recs]]
    return st, np.log(np.clip(fr, 1e-6, None))


def run_arm(name, start, logits):
    t0 = time.time()
    tr, best, last = [], {}, {}
    for b in range(0, N, a.batch):
        idx = list(range(b, min(b + a.batch, N)))
        t, bp, lp = refine(idx, {k: v[idx] for k, v in start.items()}, logits[idx])
        tr.append(t)
        for k in bp:
            best.setdefault(k, []).append(bp[k]); last.setdefault(k, []).append(lp[k])
        print(f'  {name}: {idx[-1] + 1}/{N} frames  ({time.time() - t0:.0f} s)', flush=True)
    cat = lambda D: {k: np.concatenate(v) for k, v in D.items()}
    return np.concatenate(tr), cat(best), cat(last), (time.time() - t0) / (N * a.steps)


target = np.concatenate([rietveld_rwp(list(range(b, min(b + a.batch, N)))) for b in range(0, N, a.batch)])
arms = {'cif': ({k: np.full(N, v) for k, v in CIF_START.items()}, np.zeros((N, 3))),
        'encoder': starts_from(df)}
results = {}
for name, (st, lg) in arms.items():
    results[name] = run_arm(name, st, lg)


def steps_to(tr, thr):
    hit = tr <= thr[:, None]
    return np.where(hit.any(1), hit.argmax(1), tr.shape[1])


R = pd.DataFrame({'row': [r['row'] for r in recs], 'folder': [r['folder'] for r in recs],
                  'GE_filenumber': [r['GE'] for r in recs], 'rwp_rietveld_values': target})
for n, k in enumerate(LAT):
    R[f'rietveld__{k}'] = [r['lat'][n] for r in recs]
for n, p in enumerate(PH):
    R[f'rietveld__scale_fraction_{p}'] = [r['sfrac'][n] for r in recs]
    R[f'rietveld__weight_fraction_{p}'] = [r['wfrac'][n] for r in recs]
traces = {}
for name, (tr, best, last, sps) in results.items():
    fin = np.nanmin(np.where(np.isfinite(tr), tr, np.nan), 1)
    traces[name] = tr
    R[f'{name}__rwp_start'] = tr[:, 0]
    R[f'{name}__rwp_best'] = fin
    R[f'{name}__steps_to_within_2pct_of_best'] = steps_to(tr, fin * 1.02)
    R[f'{name}__steps_to_rietveld_rwp'] = steps_to(tr, target)
    R[f'{name}__seconds_per_step_per_frame'] = sps
    for k in LAT + MU + SH:
        R[f'{name}__refined__{k}'] = best[k]
    for n, p in enumerate(PH):
        R[f'{name}__refined__scale_fraction_{p}'] = best['frac'][:, n]
R.to_csv(f'{stem}.csv', index=False)
np.savez_compressed(f'{stem}_traces.npz', **traces, rwp_rietveld_values=target)

wf = np.array([r['wfrac'] for r in recs])
present = {'steel__lat_a': np.ones(N, bool), 'alpha__lat_a': wf[:, 1] > 0.02,
           'alpha__lat_c': wf[:, 1] > 0.02, 'beta__lat_a': (wf[:, 2] > 0.02) & (R['rietveld__beta__lat_a'] != 3.19)}
names = [n for n in ('cif', 'encoder') if n in results]
print('\n' + '=' * 104)
print(f'REFINEMENT FROM DIFFERENT STARTING VALUES -- {N} frames, {a.steps} steps, the Rietveld refinement\'s')
print(f'conditions, 2-theta {a.window[0]}-{a.window[1]} deg. Target per frame: R_wp of the Rietveld values '
      f'under these conditions (median {np.median(target):.4f}).')
print('=' * 104)
print(f'{"start":12s}{"R_wp at":>10s}{"best":>9s}{"steps to within":>18s}{"steps to reach":>16s}{"never reach":>14s}')
print(f'{"":12s}{"start":>10s}{"R_wp":>9s}{"2% of best":>18s}{"Rietveld R_wp":>16s}{"Rietveld R_wp":>14s}')
for n in names:
    c = R
    never = int((c[f'{n}__steps_to_rietveld_rwp'] >= a.steps).sum())
    print(f'{n:12s}{c[f"{n}__rwp_start"].median():10.4f}{c[f"{n}__rwp_best"].median():9.4f}'
          f'{c[f"{n}__steps_to_within_2pct_of_best"].median():18.0f}{c[f"{n}__steps_to_rietveld_rwp"].median():16.0f}'
          f'{never:>9d}/{N}')
print('  (medians over frames; "steps" = optimizer steps; a frame that never reaches the Rietveld R_wp counts as '
      f'{a.steps})')
print('\nmedian R_wp vs step:')
cols_ = sorted({s for s in (0, 5, 10, 20, 50, 100, 200, a.steps - 1) if s < a.steps})
print(f'{"start":12s}' + ''.join(f'{s:>9d}' for s in cols_))
for n in names:
    med = np.nanmedian(np.where(np.isfinite(traces[n]), traces[n], np.nan), 0)
    print(f'{n:12s}' + ''.join(f'{med[s]:9.4f}' for s in cols_))
print('\nrefined parameters vs the Rietveld values (mean |difference|; lattice in pm, only where the phase '
      '> 2 wt%;\nscale fractions in fraction units):')
print(f'{"start":12s}' + ''.join(f'{k.replace("__lat_", " "):>14s}' for k in LAT)
      + ''.join(f'{"frac " + p:>12s}' for p in PH))
for n in names:
    line = f'{n:12s}'
    for k in LAT:
        m = present[k]
        line += f'{100 * np.mean(np.abs(R[f"{n}__refined__{k}"][m] - R[f"rietveld__{k}"][m])):14.3f}'
    for p in PH:
        line += f'{np.mean(np.abs(R[f"{n}__refined__scale_fraction_{p}"] - R[f"rietveld__scale_fraction_{p}"])):12.4f}'
    print(line)
print(f'\nwrote {stem}.csv and {stem}_traces.npz')