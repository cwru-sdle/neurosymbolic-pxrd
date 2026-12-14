#!/usr/bin/env python3
"""
measure_real_noise.py -- empirical noise estimation on azimuthally integrated patterns.

Estimates counting scale, additive readout noise, and bin-to-bin correlation on
max-normalised 2000-bin patterns (3-13 deg 2-theta) in the parameterisation of
xrd_data.NoiseConfig:

    var(y_i) = kappa^2 * sigma_pyFAI,i^2 + sigma_g^2 = y_i / C + sigma_g^2,
    corr(y_i, y_{i+k}) = rho_k  ~  exp(-k^2 / (2 * ell^2)).

Because high-count synchrotron patterns (~5e6 counts at peak) have background shot
noise (~1e-4 of peak) smaller than weak inter-peak diffraction features, single-frame
smoothing residuals conflate real structure with noise. Instead, the default 'pairs'
mode takes differences d = y_t - a * y_{t+1} between consecutive frames of a run over
masked background bins after removing slow drift with a degree-8 Chebyshev fit.

Usage:
    python src/measure_real_noise.py             # 1500 random consecutive-frame pairs
    python src/measure_real_noise.py --n 0       # all pairs
    python src/measure_real_noise.py --selftest  # synthetic recovery test (needs corpus/)

Writes results/noise/noise_frames.csv and data/reference/noise_model_2theta.json.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import grey_closing, grey_opening, binary_dilation
from scipy.signal import savgol_coeffs

import paths
from xrd_targets import TTH_GRID

# one detector pixel (det0.poni: 200 um at 972.8 mm) in 0.005-deg bins
PIXEL_BINS = np.degrees(0.2 / 972.79) / 0.005

NLAG = 6
H21 = savgol_coeffs(21, 2)          # single-pattern smooth
DETREND_DEG = 8                     # frame differences: global Chebyshev detrend
_XN = np.linspace(-1.0, 1.0, len(TTH_GRID))


def detrend(d, m):
    """d minus a degree-8 Chebyshev least-squares fit over the background bins m."""
    c = np.polynomial.chebyshev.chebfit(_XN[m], d[m], DETREND_DEG)
    return d - np.polynomial.chebyshev.chebval(_XN, c)


def fit_ell(rho):
    """Gaussian correlation length (bins) that best matches rho_1..K."""
    k = np.arange(1, len(rho) + 1)
    ells = np.linspace(0.05, 6.0, 600)
    err = [np.sum((np.exp(-0.5 * (k / l) ** 2) - rho) ** 2) for l in ells]
    i = int(np.argmin(err))
    return float(ells[i]), float(np.sqrt(err[i] / len(rho)))


def smooth(y, H):
    return np.convolve(y, H, mode='same')       # symmetric weights: conv == corr


def background_mask(y, k=3.0, env=41, grow=20, edge=31):
    """True where the bin is background: the smoothed pattern is within k noise sd of a
    morphological lower envelope; every peak and +-grow bins of tail excluded."""
    s = smooth(y, H21)
    d = np.diff(y)
    sd = 1.4826 * np.median(np.abs(d - np.median(d))) / np.sqrt(2)
    lower = grey_closing(grey_opening(s, size=env), size=env // 2)
    peak = binary_dilation((s - lower) > k * max(sd, 1e-12), iterations=grow)
    m = ~peak
    m[:edge] = m[-edge:] = False
    return m


def resid_stats(rho, H):
    """Variance factor and lag correlations of (x - smooth_H(x)) for noise with
    correlations rho (lags 1..K)."""
    K, W = len(rho), len(H)
    n = W + 2 * K + 1
    R = np.eye(n)
    for k, r in enumerate(rho, start=1):
        R += r * (np.eye(n, k=k) + np.eye(n, k=-k))
    c = n // 2
    rows = []
    for j in range(c - K, c + K + 1):
        e = np.zeros(n); e[j] = 1.0
        e[j - W // 2: j + W // 2 + 1] -= H
        rows.append(e)
    A = np.array(rows)
    C = A @ R @ A.T
    f = C[K, K]
    return f, np.array([C[K, K + k] / f for k in range(1, K + 1)])


def rho_model(c, L, K=NLAG):
    """White noise averaged over a box of L bins (pixel splitting): 1 - k/L, scaled by c."""
    return c * np.clip(1.0 - np.arange(1, K + 1) / L, 0.0, None)


def invert_rho(rho_obs, H):
    """True correlations from those of the smoothed residual. Nonparametric (damped
    fixed point, kept inside |rho| < 1) and the 2-parameter triangle fit; returns both."""
    rho = np.array(rho_obs, float)
    for _ in range(200):
        _, m = resid_stats(rho, H)
        rho = np.clip(rho + 0.5 * (np.asarray(rho_obs) - m), -0.99, 0.99)
    best = (np.inf, 0.0, 1.0)
    for L in np.linspace(1.0, 10.0, 91):
        for c in np.linspace(0.0, 1.0, 41):
            _, m = resid_stats(rho_model(c, L), H)
            e = float(np.sum((m - rho_obs) ** 2))
            if e < best[0]:
                best = (e, c, L)
    e, c, L = best
    return rho, (c, L, float(np.sqrt(e / NLAG)))


def lag_acf(r, m):
    rm = np.where(m, r, 0.0)
    out = []
    for k in range(1, NLAG + 1):
        both = m[:-k] & m[k:]
        out.append((rm[:-k] * rm[k:])[both].sum() / max((rm[:-k] ** 2)[both].sum(), 1e-300))
    return np.array(out)


def binned_fit(x, z, nb=20):
    """z = a x + b on quantile-binned means (means: unbiased variance)."""
    q = np.quantile(x, np.linspace(0, 1, nb + 1))
    xb, zb = [], []
    for lo, hi in zip(q[:-1], q[1:]):
        sel = (x >= lo) & (x <= hi)
        if sel.sum() > 10:
            xb.append(np.mean(x[sel])); zb.append(np.mean(z[sel]))
    xb, zb = np.array(xb), np.array(zb)
    if len(xb) < 3 or np.ptp(xb) <= 0:
        return np.nan, np.nan
    a, b = np.polyfit(xb, zb, 1)
    if a < 0:
        a, b = 0.0, float(np.mean(zb))
    elif b < 0:
        a, b = float(np.sum(xb * zb) / np.sum(xb * xb)), 0.0
    return float(a), float(b)


def consecutive_pairs(meta):
    """(i, j) row pairs of consecutive frames of the same run (by GE file number)."""
    m = meta.reset_index(drop=True)
    key = 'GE_filenumber' if 'GE_filenumber' in m else None
    out = []
    for _, g in m.groupby('folder'):
        g = g.sort_values(key) if key else g
        r = g.index.to_numpy()
        if key:
            ok = np.diff(g[key].to_numpy()) > 0
            r0, r1 = r[:-1][ok], r[1:][ok]
        else:
            r0, r1 = r[:-1], r[1:]
        out += list(zip(r0, r1))
    return np.array(out, dtype=int)


def frame_row(y, s, i, nbg, ka2, sg2, pair=-1):
    y, s = y.astype(float), s.astype(float)
    ok = (s > 0) & (s < 1) & (y > 0)
    c_file = float(np.median(y[ok] / s[ok] ** 2))       # counts at max from pyFAI's sigma
    return {'row': int(i), 'pair_row': int(pair), 'n_bg_bins': nbg, 'kappa': float(np.sqrt(ka2)),
            'sigma_g': float(np.sqrt(max(sg2, 0.0))), 'C_file': c_file,
            'C_eff': c_file / ka2 if ka2 > 0 else np.inf,
            'bg_level': float(np.median(y[background_mask(y)]))}


def measure_pairs(I, S, pairs, say=print):
    rng = np.random.default_rng(0)
    cache, acfs = [], []
    for i, j in pairs:
        y1, y2 = I[i].astype(float), I[j].astype(float)
        m = background_mask(y1) & background_mask(y2)
        if m.sum() < 100:
            cache.append(None); continue
        a = float(np.sum(y1[m] * y2[m]) / np.sum(y2[m] ** 2))
        r = detrend(y1 - a * y2, m)
        cache.append((m, r, a))
        acfs.append(lag_acf(r, m))
    rho = np.nanmedian(np.array(acfs), axis=0)
    f = 1.0 - (DETREND_DEG + 1) / np.median([cc[0].sum() for cc in cache if cc is not None])
    ell, err = fit_ell(rho)
    say(f'frame-difference lag correlations rho_1..{NLAG} (median): {np.round(rho, 3)}')
    say(f'  Gaussian correlation length ell = {ell:.2f} bins (rms misfit {err:.3f}); '
        f'pixel footprint {PIXEL_BINS:.2f} bins')
    X, Z = [], []
    for (i, j), cc in zip(pairs, cache):
        if cc is None:
            continue
        m, r, a = cc
        w = 1 + a * a
        x = (S[i][m].astype(float) ** 2 + a * a * S[j][m].astype(float) ** 2) / w
        z = r[m] ** 2 / f / w
        if len(x) > 400:
            k = rng.choice(len(x), 400, replace=False); x, z = x[k], z[k]
        X.append(x); Z.append(z)
    ka2, sg2 = binned_fit(np.concatenate(X), np.concatenate(Z))
    say(f'pooled fit: kappa {np.sqrt(ka2):.3f}, sigma_g {np.sqrt(sg2):.2e}')
    rows = []
    for (i, j), cc in zip(pairs, cache):
        if cc is None:
            continue
        m, r, a = cc
        w = 1 + a * a
        x = (S[i][m].astype(float) ** 2 + a * a * S[j][m].astype(float) ** 2) / w
        sgf = float(np.mean(r[m] ** 2 / f / w - ka2 * x))
        rows.append(frame_row(I[i], S[i], i, int(m.sum()), ka2, sgf, pair=j))
    return pd.DataFrame(rows), rho


def measure_single(I, S, idx, say=print):
    cache, acfs = [], []
    for j in idx:
        y = I[j].astype(float)
        m = background_mask(y)
        r = y - smooth(y, H21)
        cache.append((m, r)); acfs.append(lag_acf(r, m))
    rho_obs = np.nanmedian(np.array(acfs), axis=0)
    _, (c, L, err) = invert_rho(rho_obs, H21)
    rho = rho_model(c, L)                               # single-pattern: the parametric one
    f, _ = resid_stats(rho, H21)
    say(f'residual lag correlations (median): {np.round(rho_obs, 3)} -> triangle {c:.2f} x {L:.2f} bins '
        f'(rms misfit {err:.3f}) -> rho {np.round(rho, 3)}')
    if err > 0.05:
        say('  !! residuals are not noise-like: weak structure dominates -- use the default (pairs) method')
    X, Z = [], []
    for j, (m, r) in zip(idx, cache):
        X.append(S[j][m].astype(float) ** 2); Z.append(r[m] ** 2 / f)
    ka2, sg2 = binned_fit(np.concatenate(X), np.concatenate(Z))
    rows = [frame_row(I[j], S[j], j, int(m.sum()), ka2,
                      float(np.mean(r[m] ** 2 / f - ka2 * S[j][m].astype(float) ** 2)))
            for j, (m, r) in zip(idx, cache)]
    return pd.DataFrame(rows), rho


def summarize(F, rho, say=print):
    G = F[np.isfinite(F.kappa) & (F.n_bg_bins >= 100)]
    q = lambda c, p: float(np.nanpercentile(G[c], p))
    Ce = G.C_eff[np.isfinite(G.C_eff)]
    say(f'\n{len(G)} frames (of {len(F)}) with >= 100 background bins')
    say(f'  kappa (real / pyFAI Poisson sigma): {G.kappa.median():.3f}')
    say(f'  C_file (counts at max, pyFAI)      : median {G.C_file.median():.3g}  '
        f'(5-95 %: {q("C_file", 5):.3g}-{q("C_file", 95):.3g})')
    say(f'  C_eff = C_file / kappa^2           : median {Ce.median():.3g}  '
        f'(5-95 %: {np.percentile(Ce, 5):.3g}-{np.percentile(Ce, 95):.3g})')
    say(f'  sigma_g (additive, rel. to max)    : median {G.sigma_g.median():.2e}  '
        f'(5-95 %: {q("sigma_g", 5):.2e}-{q("sigma_g", 95):.2e}); '
        f'{(G.sigma_g == 0).mean():.0%} of frames show none')
    bgl = G.bg_level.median()
    pois, add = bgl / Ce.median(), G.sigma_g.median() ** 2
    say(f'  at the median background level ({bgl:.3f} of max): Poisson var {pois:.2e} vs additive '
        f'{add:.2e} -> ' + ('Poisson-dominated' if pois > add else 'additive-dominated'))
    ell, _ = fit_ell(rho)
    say(f'  bin-to-bin correlation rho_1..{NLAG}: {np.round(rho, 3)}  -> Gaussian length ell {ell:.2f} bins')
    prior_check(Ce, G.sigma_g, ell, say)
    sg_hi = q('sigma_g', 95)
    return {
        'noise_counts_lo': float(f'{np.percentile(Ce, 5):.3g}'),
        'noise_counts_hi': float(f'{np.percentile(Ce, 95):.3g}'),
        'noise_gauss_lo': float(f'{max(q("sigma_g", 5), 1e-6):.3g}') if sg_hi > 0 else 0.0,
        'noise_gauss_hi': float(f'{sg_hi:.3g}'),
        'noise_corr': [float(f'{r:.3f}') for r in rho if abs(r) > 0.02],
        'noise_corr_len': float(f'{ell:.3g}'),
        'rwp_counts': float(f'{Ce.median():.3g}'),
        'rwp_sigma_gauss': float(f'{G.sigma_g.median():.3g}'),
    }


def prior_check(Ce, sg, ell, say=print):
    """Compare measured noise bounds against CONFIG in train.py (parsed by regex to avoid importing lightning)."""
    import re
    from pathlib import Path
    try:
        txt = (Path(__file__).resolve().parent / 'train.py').read_text()
        g = lambda k: float(re.search(rf'^\s*{k}=([0-9.eE+-]+)', txt, re.M).group(1))
        cl = re.search(r'^\s*noise_corr_len=\(([^,]+),([^)]+)\)', txt, re.M)
        P = {'C': (g('noise_counts_lo'), g('noise_counts_hi')),
             'sg': (g('noise_gauss_lo'), g('noise_gauss_hi')),
             'ell': (float(cl.group(1)), float(cl.group(2))) if cl else (0.0, 0.0)}
    except Exception as e:                                  # pragma: no cover
        say(f'  (could not read the training noise prior: {e})'); return
    inC = np.mean((Ce >= P['C'][0]) & (Ce <= P['C'][1]))
    insg = np.mean(sg <= P['sg'][1])
    say(f'\ntraining noise prior (train.py) vs these data:')
    say(f'  counts C   prior [{P["C"][0]:.3g}, {P["C"][1]:.3g}]  -> {inC:.0%} of frames inside')
    say(f'  sigma_g    prior [{P["sg"][0]:.3g}, {P["sg"][1]:.3g}]  -> {insg:.0%} of frames at or below the top')
    say(f'  ell (bins) prior [{P["ell"][0]:.3g}, {P["ell"][1]:.3g}]  -> measured {ell:.2f}: '
        + ('inside' if P['ell'][0] <= ell <= P['ell'][1] else 'OUTSIDE'))


def selftest(n=40, C0=4e6):
    """Simulated 'consecutive frames' that share weak structure (small bumps below the
    peak-mask threshold) and have independent correlated noise of known parameters."""
    import glob
    files = sorted(glob.glob(str(paths.PATTERNS / 'pattern_*/pattern.npy')))[:n]
    if not files:
        raise SystemExit(f'no simulated patterns under {paths.PATTERNS}')
    rng = np.random.default_rng(1)
    x = np.arange(2000)
    for kern, kappa, sg in (([0.5, 1, 0.5], 0.9, 0.0), ([0.3, 1, 0.3], 2.0, 1e-4), ([0, 1, 0], 1.0, 5e-5)):
        kern = np.array(kern, float) / np.linalg.norm(kern)
        rt = [float(np.sum(kern[:-k] * kern[k:])) if k < len(kern) else 0.0 for k in (1, 2, 3)]
        I, S, meta = [], [], []
        for t, fpath in enumerate(files):
            y = np.load(fpath)[:, 1]
            bumps = sum(rng.uniform(1e-4, 4e-4) * np.exp(-0.5 * ((x - c) / rng.uniform(2, 5)) ** 2)
                        for c in rng.uniform(0, 2000, 60))           # shared weak structure
            s_file = np.sqrt(np.clip(y + bumps, 0, None) / C0)
            for frame in range(2):
                cz = lambda: np.convolve(rng.standard_normal(2002), kern, 'valid')
                I.append(y + bumps + kappa * s_file * cz() + sg * cz()); S.append(s_file)
                meta.append({'folder': f'run{t}', 'GE_filenumber': frame})
        I, S = np.array(I), np.array(S)
        for method in ('pairs', 'single'):
            silent = lambda *_: None
            if method == 'pairs':
                F, rho = measure_pairs(I, S, consecutive_pairs(pd.DataFrame(meta)), say=silent)
            else:
                F, rho = measure_single(I, S, np.arange(0, len(I), 2), say=silent)
            print(f'selftest {method:6s} kappa {F.kappa.median():.2f} (true {kappa})  '
                  f'sigma_g {F.sigma_g.median():.1e} (true {sg:.1e})  '
                  f'rho {np.round(rho[:3], 2)} (true {np.round(rt, 2)})')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--npz', default=str(paths.REAL_NPZ))
    ap.add_argument('--meta', default=str(paths.REAL_META))
    ap.add_argument('--n', type=int, default=1500, help='random pairs / frames (0 = all)')
    ap.add_argument('--method', choices=('pairs', 'single'), default='pairs')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--selftest', action='store_true')
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    d = np.load(a.npz)
    if 'tth' not in d.files or np.abs(d['tth'] - TTH_GRID).max() > 1e-9:
        raise SystemExit(f'{a.npz} is not on TTH_GRID: run src/integrate_real.py first')
    I, S = d['I'].astype(float), d['sigma'].astype(float)
    rng = np.random.default_rng(a.seed)
    if a.method == 'pairs':
        meta = pd.read_csv(a.meta)
        assert len(meta) == len(I), 'meta rows != patterns'
        P = consecutive_pairs(meta)
        if 0 < a.n < len(P):
            P = P[np.sort(rng.choice(len(P), a.n, replace=False))]
        print(f'measuring noise on {len(P)} consecutive-frame pairs ({len(I)} frames)')
        F, rho = measure_pairs(I, S, P)
    else:
        idx = np.arange(len(I)) if a.n <= 0 or a.n >= len(I) else np.sort(rng.choice(len(I), a.n, replace=False))
        print(f'measuring noise on {len(idx)} single frames')
        F, rho = measure_single(I, S, idx)
    out = paths.RESULTS / 'noise'
    out.mkdir(parents=True, exist_ok=True)
    F.to_csv(out / 'noise_frames.csv', index=False)
    rec = summarize(F, rho)
    js = paths.REFERENCE / 'noise_model_2theta.json'
    npz_path = Path(a.npz).resolve()
    proj_path = paths.PROJECT.resolve()
    src_rel = os.path.relpath(npz_path, proj_path) if npz_path.is_relative_to(proj_path) else Path(a.npz).name
    js.write_text(json.dumps({**rec, '_source': f'measure_real_noise.py ({a.method}) on {src_rel}, '
                                                f'{len(F)} frames'}, indent=2) + '\n')
    print(f'\nwrote {out / "noise_frames.csv"} and {js}')
    print('\nmeasured (for the paper / a narrow-prior ablation; the default training prior is the')
    print('instrument-bounded one in train.py):')
    for k, v in rec.items():
        print(f'    {k}={v},')


if __name__ == '__main__':
    main()