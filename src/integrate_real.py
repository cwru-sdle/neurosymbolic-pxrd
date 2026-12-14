#!/usr/bin/env python3
"""
integrate_real.py -- azimuthally integrate 2D detector TIFs onto the 2000-bin 2-theta grid.

Runs parallel pyFAI 1D integration (det0.poni, mask.edf, full 360-deg ring,
2000 bins over 3-13 deg 2-theta, full pixel splitting, Poisson errors) directly
onto TTH_GRID (3.0025 + 0.005*i deg).

Corrections applied per pixel:
  - Solid angle (correctSolidAngle=True): removes the cos^3(2theta) flat-detector
    falloff (~7 % by 11 deg), matching GSAS-II's 2D image integration.
  - Synchrotron polarization (polarization_factor=0.99): applies the azimuthal
    polarization factor per pixel before ring averaging, matching GSAS-II's 1D
    Polarization(0.99, 2th, 0) convention to within 0.04 % across 3-13 deg.

Usage:
    python src/integrate_real.py --validate 5
    python src/integrate_real.py --workers 16

Writes data/real/real_patterns_2theta.npz (tth, I, sigma; max-normalised) and
data/real/real_meta_2theta.csv. Any bin with zero valid pixels gets I = 0 and
sigma = 1e30 (zero weight in R_wp).
"""
from __future__ import annotations

import os
# Parallelism comes from the process pool; one OpenMP thread per worker avoids
# oversubscription. Must be set before numpy/pyFAI are imported.
os.environ.setdefault('OMP_NUM_THREADS', '1')

import argparse
import glob
import multiprocessing as mp
import re
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

import paths
ROOT = paths.RAW_ROOT
CSV_DIR = paths.RAW_LABELS
PONI = paths.PONI
MASK = paths.MASK
OUT_NPZ = paths.REAL_NPZ
OUT_CSV = paths.REAL_META

NPT_RADIAL = 2000
RADIAL_RANGE = (3.0, 13.0)          # 2-theta bin edges (deg)
UNIT = '2th_deg'
POLARIZATION = 0.99                  # horizontal synchrotron polarization
SOLID_ANGLE = True
TTH_GRID = RADIAL_RANGE[0] + (RADIAL_RANGE[1] - RADIAL_RANGE[0]) / NPT_RADIAL * (np.arange(NPT_RADIAL) + 0.5)
BAD_SIGMA = 1e30                     # zero weight for empty bins
METHOD = ('full', 'csr', 'cython')          # sparse matrix cached per worker
REF_METHOD = ('full', 'histogram', 'cython')
ERROR_MODEL = 'poisson'

KEEP = ['GE_filenumber', 'Frame_number', 'Temperature_pyro', 'Temp_ss_riet',
        'Phase_frac_alpha', 'WgtFrac_0', 'WgtFrac_1', 'WgtFrac_2',
        'a_0', 'a_1', 'c_1', 'a_2', 'Rwp', 'chisq',
        'Mustrain_0', 'Mustrain_1', 'Mustrain_2', 'Size_0', 'Size_1', 'Size_2',
        'Scale_0', 'Scale_1', 'Scale_2']


def match_folders():
    """Pair each experimental run folder under ROOT with its *_seq_int1*.csv label file."""
    folders = sorted(f for f in os.listdir(ROOT)
                     if (ROOT / f).is_dir() and not f.startswith('.'))
    csvs = sorted(glob.glob(str(CSV_DIR / '*.csv')))
    out = {}
    for folder in folders:
        for c in csvs:
            base = Path(c).stem
            cut = base.lower().find('_seq_int1')
            if cut != -1 and base[:cut].lower() == folder.lower():
                out[folder] = c
                break
    return out


def load_geometry():
    import fabio
    import pyFAI
    ai = pyFAI.load(str(PONI))
    mask = (fabio.open(str(MASK)).data != 0).astype(np.int8)  # nonzero == masked
    return ai, mask


def read_image(tif):
    import fabio
    return np.nan_to_num(fabio.open(tif).data.astype(np.float64))


def integrate(ai, img, mask, method):
    return ai.integrate1d(
        img, NPT_RADIAL, radial_range=RADIAL_RANGE, unit=UNIT,
        mask=mask, correctSolidAngle=SOLID_ANGLE,
        polarization_factor=POLARIZATION, method=method,
        error_model=ERROR_MODEL)


def build_tasks():
    """Build ordered (folder, group, tif, ge, labels) tuples for parallel integration."""
    pairs = match_folders()
    print(f'\n{len(pairs)} folder/CSV pairs: {list(pairs)}\n')
    tasks, summary = [], {}
    for folder, csv_path in pairs.items():
        df = pd.read_csv(csv_path)
        if 'GE_filenumber' not in df.columns or 'WgtFrac_1' not in df.columns:
            print(f'  {folder}: missing required columns, skipped')
            continue
        df = df.dropna(subset=['WgtFrac_0', 'WgtFrac_1', 'WgtFrac_2'])
        by_ge = {}
        for _, r in df.iterrows():
            by_ge[int(r['GE_filenumber'])] = {
                k: (float(r[k]) if k in r.index else np.nan) for k in KEEP}
        group = 'W' if folder.lower().startswith('w') else 'V'

        tifs = sorted(glob.glob(str(ROOT / folder / '*' / 'ff'
                                    / 'ff_*_sum_norm_dc_0.tif')))
        for tif in tifs:
            m = re.search(r'ff_(\d+)_sum', os.path.basename(tif))
            if m and int(m.group(1)) in by_ge:
                ge = int(m.group(1))
                tasks.append((folder, group, tif, ge, by_ge[ge]))
        summary[folder] = (len(tifs), len(by_ge))
    return tasks, summary


_W: dict = {}


def _init_worker():
    ai, mask = load_geometry()
    _W.update(ai=ai, mask=mask)


def _process(task):
    folder, group, tif, ge, labels = task
    img = read_image(tif)
    res = integrate(_W['ai'], img, _W['mask'], METHOD)
    tth, inten = np.asarray(res.radial), np.asarray(res.intensity)
    sigma = (np.asarray(res.sigma) if getattr(res, 'sigma', None)
             is not None else np.full_like(inten, np.nan))

    if tth.shape != TTH_GRID.shape or np.abs(tth - TTH_GRID).max() > 1e-4:
        raise RuntimeError(f'pyFAI bins differ from TTH_GRID (max {np.abs(tth - TTH_GRID).max():.2e} deg)')
    good = np.isfinite(inten) & (inten != 0) & np.isfinite(sigma) & (sigma > 0)
    if good.sum() < 0.5 * len(inten):
        return folder, None, None, f'    {ge}: only {good.sum()}/{len(inten)} valid bins, skipped'

    I = np.where(good, inten, 0.0)
    imax = float(I.max())
    S = np.where(good, sigma, BAD_SIGMA * imax)
    top = np.sort(I)[-4:]
    spike = top[-1] / max(top[0], 1e-12)

    row = {'folder': folder, 'group': group, 'tif': tif,
           'i_max': imax, 'max_spikiness': spike,
           'n_bad_bins': int((~good).sum())}
    row.update(labels)
    return folder, (I / imax).astype(np.float32), (S / imax).astype(np.float32), row


def validate(tasks, n):
    """Compare csr vs histogram integration on n sampled frames."""
    ai, mask = load_geometry()
    picks = tasks[::max(1, len(tasks) // n)][:n]
    for folder, _, tif, ge, _ in picks:
        t0 = time.perf_counter()
        img = read_image(tif)
        t_read = time.perf_counter() - t0

        t0 = time.perf_counter()
        ref = integrate(ai, img, mask, REF_METHOD)
        t_hist = time.perf_counter() - t0

        integrate(ai, img, mask, METHOD)             # first call builds matrix
        t0 = time.perf_counter()
        new = integrate(ai, img, mask, METHOD)
        t_csr = time.perf_counter() - t0

        a, b = np.asarray(ref.intensity), np.asarray(new.intensity)
        ok = np.isfinite(a) & (a != 0)
        rel_I = np.max(np.abs(b[ok] - a[ok]) / np.abs(a[ok]))
        sa, sb = np.asarray(ref.sigma), np.asarray(new.sigma)
        rel_S = np.nanmax(np.abs(sb[ok] - sa[ok]) / np.maximum(np.abs(sa[ok]), 1e-12))
        print(f'{folder} ge={ge}: read {t_read:.2f}s  histogram {t_hist:.2f}s  '
              f'csr {t_csr:.3f}s  | max rel diff I={rel_I:.2e} sigma={rel_S:.2e}')


def main():
    global ROOT, CSV_DIR
    ap = argparse.ArgumentParser()
    ap.add_argument('--raw-root', type=Path, default=ROOT,
                    help='directory holding raw 2D detector runs (default: paths.RAW_ROOT / $XRD_RAW_DATA)')
    ap.add_argument('--labels-dir', type=Path, default=CSV_DIR,
                    help='directory holding *_seq_int1*.csv files (default: paths.RAW_LABELS / $XRD_LABELS)')
    ap.add_argument('--workers', type=int,
                    default=(len(os.sched_getaffinity(0))
                             if hasattr(os, 'sched_getaffinity')
                             else (os.cpu_count() or 1)))
    ap.add_argument('--validate', type=int, default=0, metavar='N',
                    help='compare csr vs histogram on N frames, then exit')
    args = ap.parse_args()
    ROOT = Path(args.raw_root)
    CSV_DIR = Path(args.labels_dir)
    if not ROOT.is_dir():
        raise SystemExit(f'Raw detector directory not found: {ROOT} (set XRD_RAW_DATA or pass --raw-root)')
    if not CSV_DIR.is_dir():
        raise SystemExit(f'Reference label CSV directory not found: {CSV_DIR} (set XRD_LABELS or pass --labels-dir)')

    ai, mask = load_geometry()
    lam_A = ai.wavelength * 1e10
    print(f'poni wavelength = {lam_A:.5f} A   dist = {ai.dist:.4f} m')
    print(f'mask: {mask.shape}, {100*mask.mean():.2f}% masked')

    print(f'2-theta bins: {NPT_RADIAL} over {RADIAL_RANGE} deg, centres '
          f'[{TTH_GRID[0]:.4f}, {TTH_GRID[-1]:.4f}]; solid angle {SOLID_ANGLE}, '
          f'polarization {POLARIZATION}')
    try:
        from xrd_targets import TTH_GRID as _T
        assert np.abs(_T - TTH_GRID).max() < 1e-12, 'xrd_targets.TTH_GRID differs'
    except ImportError:
        pass

    tasks, summary = build_tasks()
    if args.validate:
        validate(tasks, args.validate)
        return

    print(f'{len(tasks)} frames to integrate on {args.workers} workers')
    I_all, S_all, rows, n_ok = [], [], [], Counter()
    t0 = time.perf_counter()
    ctx = mp.get_context('spawn')
    with ProcessPoolExecutor(args.workers, mp_context=ctx,
                             initializer=_init_worker) as ex:
        # map() preserves task order, so output order matches the serial loop
        for i, (folder, Iq, Sq, info) in enumerate(
                ex.map(_process, tasks, chunksize=4), 1):
            if Iq is None:
                print(info)
            else:
                I_all.append(Iq)
                S_all.append(Sq)
                rows.append(info)
                n_ok[folder] += 1
            if i % 200 == 0 or i == len(tasks):
                el = time.perf_counter() - t0
                print(f'  {i}/{len(tasks)}  {el/60:.1f} min elapsed, '
                      f'~{el/i*(len(tasks)-i)/60:.1f} min left', flush=True)

    for folder, (n_tifs, n_lab) in summary.items():
        print(f'  {folder}: {n_ok[folder]} patterns integrated '
              f'(of {n_tifs} tifs, {n_lab} labelled rows)')

    if not rows:
        raise SystemExit('nothing integrated -- check paths')

    meta = pd.DataFrame(rows)
    OUT_NPZ.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT_NPZ, tth=TTH_GRID,
                        I=np.asarray(I_all, dtype=np.float32),
                        sigma=np.asarray(S_all, dtype=np.float32))
    nb = int((meta.n_bad_bins > 0).sum())
    if nb:
        print(f'NOTE: {nb} patterns have bins without valid pixels (I=0, zero weight).')
    meta.to_csv(OUT_CSV, index=False)
    print(f'\n{len(meta)} patterns -> {OUT_NPZ} and {OUT_CSV}')

    bad = meta[meta.max_spikiness > 3.0]
    if len(bad):
        print(f'WARNING: {len(bad)} patterns where the max is >3x the 4th '
              f'highest point -- likely a surviving hot pixel distorting the '
              f'normalisation. Inspect these before trusting them.')


if __name__ == '__main__':
    main()