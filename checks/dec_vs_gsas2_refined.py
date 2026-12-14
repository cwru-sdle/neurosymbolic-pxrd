#!/usr/bin/env python3
"""
dec_vs_gsas2_refined.py -- does the decoder reproduce GSAS-II at the REFINED parameters
of the reference (Whitney et al., 2025) sequential refinements?

Two independent tests, both on the parameters GSAS-II actually refined for every frame:

A. PER REFLECTION, against GSAS-II's own output (no GSAS-II needed)
   Every row of a *_seq_int1_all_riet.csv stores, for each reflection of the three
   phases, what GSAS-II computed in that refinement: d, 2-theta position, Gaussian
   variance sig, Lorentzian FWHM gam, intensity correction Icorr and texture factor
   Prfo. The decoder is run with that row's refined values (cells, phase scales,
   microstrain, size and LGmix as stored; Uiso 0.01; their instrument file) and its
   per-reflection quantities (decoder aux) are compared with the stored ones:
     d, position     decoder's own cell -> d -> GetReflPos (zero, DisplaceX/Y = one
                     constant set per run, fitted ONCE to all stored positions of the run)
     sig, gam        GetSampleSigGam + GetReflSigGamCW
     Prfo            cylindrical SH (SHPOcal): the 6 coefficients were not saved, so they
                     are fitted by linear least squares to the stored Prfo of the row
                     (steel 3 coefficients / 5 reflections, alpha 2 / 14, beta 1 / 5):
                     the residual tests whether GSAS-II's numbers lie on the decoder's SH
                     basis.  NOTE: the CSV stores Prfo in single precision (~6e-8).
     intensity       Icorr_stored / Icorr_decoder must be ONE constant per frame (the
                     histogram scale, not stored) across every reflection of every phase;
                     its spread tests multiplicity, Lorentz, polarization, Vst and the
                     phase scale (decoder run with the stored Prfo, so texture cancels).
   Phases below --present (1 wt%) are not scored.

B. FULL PATTERN, GSAS-II recomputed (needs the GSAS-II environment, paths.GSAS2_ENV)
   For every --every-th frame, GSAS-II's scripting interface computes the pattern from
   the same refined values (as simulate.py does: 2000 points = TTH_GRID, their
   instrument file, SH texture with the coefficients from A, zero/displacement, Uiso
   0.01, no background, histogram scale 1) and the decoder computes it from the same
   dict. Reported per frame:
     max |y_dec - y_G2| / max y_G2                 pointwise
     Rwp of each on the observed pyFAI pattern     same 1/sigma^2 weights, same closed-form
                                                   scale + 7 Chebyshev, 3-11.05 deg
     GSAS-II's recomputed reflection list vs the decoder (pos, sig, gam, |F|^2, Prfo, Icorr)
   --geometry pyfai (default when compare_with_rietveld.py output exists): the per-frame
   zero shift that puts the refined values on our 2-theta axis, no displacement (the
   paper's "Rietveld values, their instrument" setting: realistic Rwp ~0.1).
   --geometry reference: the stored reference (Whitney et al., 2025) zero/displacement;
   Rwp ~0.3-0.4 because their 2-theta axis differs from ours, identical for both models.

OUTPUT (--out, default results/decoder_vs_gsas2/)
    per_reflection.csv        test A, one row per reflection per frame
    per_frame.csv             test A summary per frame (+ test B columns)
    gsas2_reflections.csv     test B per reflection (GSAS-II recomputed vs decoder)
    geometry.csv              zero / DisplaceX / DisplaceY per run (test A)
    patterns_example.npz      the frame shown in panel a
    table_decoder_vs_gsas2.tex, summary.txt, fig_decoder_vs_gsas2.{pdf,png,svg}

    # per-reflection test on every frame of every run (seconds per run, CPU is fine)
    python checks/dec_vs_gsas2_refined.py --skip-gsas2
    # both tests, one run, GSAS-II on every 5th frame
    python checks/dec_vs_gsas2_refined.py --runs V5-1_insitu --every 5
    # redraw figure/table from the CSVs
    python checks/dec_vs_gsas2_refined.py --plot-only
"""
from __future__ import annotations

import sys as _sys, pathlib as _pl
_sys.path.insert(0, str(_pl.Path(__file__).resolve().parent.parent / 'src'))   # run from anywhere

import argparse, contextlib, glob, math, re, tempfile, time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

torch.set_default_dtype(torch.float64)
from xrd_decoder_model import (INSTRUMENT_081723, build_ti64_decoder_2theta, reciprocal_metric,
                               read_instprm)
from symbolic_xrd_decoder import sh_po_factor

try:
    import paths
except ImportError:                       # stand-alone use: every input given on the command line
    paths = None

PH = ('steel', 'alpha', 'beta')
HEXA = {'steel': False, 'alpha': True, 'beta': False}
UISO = 0.01                               # all three CIFs; the reference never refined it
CONST = 9.0e-2 / (math.pi * 200.0)        # GSAS-II displacement constant, R = 200 mm
TTH_GRID = 3.0 + 0.005 * (np.arange(2000) + 0.5)

ap = argparse.ArgumentParser(description='decoder vs GSAS-II at the refined parameters')
ap.add_argument('--labels', nargs='*', default=None,
                help='Reference *_seq_int1_all_riet.csv files (default: every one in data/labels/)')
ap.add_argument('--runs', nargs='*', default=None, help='only these runs (folder names, e.g. V5-1_insitu)')
ap.add_argument('--present', type=float, default=0.01, help='score phases above this weight fraction')
ap.add_argument('--skip-gsas2', action='store_true', help='test A only')
ap.add_argument('--every', type=int, default=5, help='test B: every N-th summed-image frame of a run')
ap.add_argument('--geometry', choices=('auto', 'pyfai', 'reference', 'lados'), default='auto')
ap.add_argument('--window', type=float, nargs=2, default=(3.0, 11.05))
ap.add_argument('--instprm', default=None, help="their instrument file (default paths.INSTPRM_REF)")
ap.add_argument('--npz', default=None, help='real_patterns_2theta.npz (test B Rwp)')
ap.add_argument('--latents', default=None, help='real_latents_2theta.csv, row-aligned with the npz')
ap.add_argument('--comparison', default=None, help='compare_with_rietveld.py per_frame.csv (pyfai zero)')
ap.add_argument('--out', default=None)
ap.add_argument('--plot-only', action='store_true')
ap.add_argument('--example-row', type=int, default=None, help='panel a: this per_frame row')
a = ap.parse_args()

P = lambda attr, fallback: Path(getattr(paths, attr)) if paths is not None else Path(fallback)
OUT = Path(a.out) if a.out else P('RESULTS', 'results') / 'decoder_vs_gsas2'
OUT.mkdir(parents=True, exist_ok=True)


# reading the reference CSV
def refl_columns(df, k):
    """[(hkl, column suffix)] of phase k, in the CSV's order."""
    out = []
    for c in df.columns:
        m = re.match(rf'Prfo_{k}:\s*\[(.*)\]', c)
        if m:
            out.append((tuple(int(v) for v in m.group(1).split(',')), f'_{k}:[{m.group(1)}]'))
    return out


def hkl_key(hkl, hexagonal):
    h, k, l = hkl
    return (h * h + h * k + k * k, abs(l)) if hexagonal else (h * h + k * k + l * l,)


def map_rows(dec_hkl, want, hexagonal):
    """index into the decoder's family table for each wanted hkl (exact triple first, else
    the unique family with the same d invariant: GSAS-II writes alpha 110 as 2-10 too)."""
    dec = [tuple(int(v) for v in r) for r in dec_hkl]
    keys = [hkl_key(r, hexagonal) for r in dec]
    rows = []
    for h in want:
        if h in dec:
            rows.append(dec.index(h)); continue
        cand = [i for i, kk in enumerate(keys) if kk == hkl_key(h, hexagonal)]
        if len(cand) != 1:
            raise ValueError(f'cannot match reflection {h}')
        rows.append(cand[0])
    return rows


def run_name(csv):
    stem = Path(csv).stem
    cut = stem.lower().find('_seq_int1')
    return stem[:cut] if cut != -1 else stem


def label_files():
    if a.labels:
        files = a.labels
    else:
        files = sorted(glob.glob(str(P('LABELS', 'data/labels') / '*_seq_int1*.csv')))
        if not files and paths is not None:
            files = sorted(glob.glob(str(P('RAW_LABELS', 'data/labels') / '*_seq_int1*.csv')))
    if a.runs:
        files = [f for f in files if run_name(f) in a.runs]
    if not files:
        raise SystemExit('no reference CSVs found (--labels / --runs)')
    return files


# test A
def fit_geometry(df, cols, lam):
    """zero, DisplaceX, DisplaceY (deg, um, um) from every stored position of present phases,
    one set for the whole run (GSAS-II GetReflPos with the stored d)."""
    y, X = [], []
    for k, p in enumerate(PH):
        pres = df[f'WgtFrac_{k}'].to_numpy() > a.present
        for hkl, suf in cols[p]:
            d = df[f'd{suf}'].to_numpy(float)[pres]
            pos = df[f'pos{suf}'].to_numpy(float)[pres]
            ok = np.isfinite(d) & np.isfinite(pos)
            b = np.degrees(2 * np.arcsin(lam / (2 * d[ok])))
            rb = np.radians(b)
            y.append(pos[ok] - b)
            X.append(np.column_stack([np.ones(ok.sum()), -CONST * np.cos(rb), -CONST * np.sin(rb)]))
    y, X = np.concatenate(y), np.concatenate(X)
    sol, *_ = np.linalg.lstsq(X, y, rcond=None)
    return sol, float(np.abs(X @ sol - y).max())


def latent_for(row, inst_mx, zero, dx, dy, sh=None, override=None):
    T = lambda v: torch.tensor(float(v))
    lat = {'steel__lat_a': T(row['a_0']), 'alpha__lat_a': T(row['a_1']), 'alpha__lat_c': T(row['c_1']),
           'beta__lat_a': T(row['a_2']),
           'phase_fractions': torch.tensor([max(float(row[f'Scale_{k}']), 1e-12) for k in range(3)]),
           'zero_shift': T(zero), 'displace_x': T(dx), 'displace_y': T(dy), 'scale_factor': T(1.0)}
    for k, p in enumerate(PH):
        lat[f'{p}__crystallite_size'] = T(float(row[f'Size_{k}']) * 1e4)        # um -> Angstrom
        lat[f'{p}__microstrain'] = T(float(row[f'Mustrain_{k}']) * 1e-6)
        lat[f'{p}__b_iso'] = T(8 * math.pi ** 2 * UISO)
    if sh is not None:
        lat.update({k: T(v) for k, v in sh.items()})
    if override is not None:
        lat.update(override)
    return lat


def list_cell(r, cols):
    """The cell GSAS-II used for the STORED reflection list: least squares on its d-spacings
    (cubic 1/d^2 = s/a^2; hexagonal 1/d^2 = 4/3 (h^2+hk+k^2)/a^2 + l^2/c^2)."""
    out = {}
    for k, p in enumerate(PH):
        H = np.array([h for h, _ in cols[p]], float)
        inv = np.array([1 / float(r[f'd{suf}']) ** 2 for _, suf in cols[p]])
        ok = np.isfinite(inv)
        if HEXA[p]:
            X = np.column_stack([4 / 3 * (H[:, 0] ** 2 + H[:, 0] * H[:, 1] + H[:, 1] ** 2), H[:, 2] ** 2])
            (A, Cc), *_ = np.linalg.lstsq(X[ok], inv[ok], rcond=None)
            out['a_1'], out['c_1'] = 1 / math.sqrt(A), 1 / math.sqrt(Cc)
        else:
            s2 = (H ** 2).sum(1)
            out[f'a_{k}'] = 1 / math.sqrt((s2[ok] * inv[ok]).sum() / (s2[ok] ** 2).sum())
    return out


def test_a(csv, inst):
    run = run_name(csv)
    df = pd.read_csv(csv, low_memory=False).dropna(subset=['WgtFrac_0', 'WgtFrac_1', 'WgtFrac_2'])
    df = df.reset_index(drop=True)
    n_ge = df.groupby('GE_filenumber').size()
    df = df.assign(summed_image=~df.duplicated('GE_filenumber', keep='last') & (df.GE_filenumber.map(n_ge) == 1))
    cols = {p: refl_columns(df, k) for k, p in enumerate(PH)}
    mx = {}
    for kind in ('Size', 'Mustrain'):
        v = df[[f'{kind}mx_{k}' for k in range(3)]].to_numpy(float) if f'{kind}mx_0' in df else np.zeros((1, 3))
        u = np.unique(np.nan_to_num(v))
        if len(u) != 1:
            raise SystemExit(f'{run}: {kind} LGmix differs between phases/frames {u}; one decoder per value needed')
        mx[kind] = float(u[0])
    dec = build_ti64_decoder_2theta(instrument=inst, size_mx=mx['Size'], mustrain_mx=mx['Mustrain'])
    rows = {p: map_rows(getattr(dec, f'_hkl_{p}').numpy(), [h for h, _ in cols[p]], HEXA[p]) for p in PH}
    geo, geo_res = fit_geometry(df, cols, inst['Lam'])
    zero, dx, dy = map(float, geo)
    print(f'{run}: {len(df)} refinements; geometry zero {zero:+.6f} deg, DisplaceX {dx:.3f} um, '
          f'DisplaceY {dy:.3f} um (max residual {geo_res:.1e} deg)', flush=True)
    phases = dec.phases
    terms = {ph.name: ph.sh_terms for ph in phases}
    recs, frames, shs = [], [], {}
    t0 = time.time()
    for i, r in df.iterrows():
        present = {p: float(r[f'WgtFrac_{k}']) > a.present for k, p in enumerate(PH)}
        # Some refinements store a reflection list evaluated at a slightly different cell than the
        # cell they store (written before the last shift of a cycle that had not converged); the
        # list is self-consistent. Evaluate those frames at the list's own cell and flag them.
        lc = list_cell(r, cols)
        cell_dev = max(abs(v / float(r[k]) - 1) for k, v in lc.items())
        cell_src = 'stored'
        if cell_dev > 1e-8:
            r = r.copy()
            for k, v in lc.items():
                r[k] = v
            cell_src = 'reflection list'
        stored = {}
        for p in PH:
            n = getattr(dec, f'_hkl_{p}').shape[0]
            prfo = np.ones(n)
            st = {q: np.full(n, np.nan) for q in ('d', 'pos', 'sig', 'gam', 'Icorr', 'Prfo')}
            for (hkl, suf), j in zip(cols[p], rows[p]):
                for q in st:
                    st[q][j] = float(r[f'{q}{suf}'])
                if np.isfinite(st['Prfo'][j]) and present[p]:
                    prfo[j] = st['Prfo'][j]
            stored[p] = (st, prfo)
        # 1) stored Prfo as override: geometry, widths, intensity factors
        ovr = {f'{p}__texture_override': torch.tensor(stored[p][1]) for p in PH}
        with torch.no_grad():
            aux = dec(latent_for(r, mx, zero, dx, dy, override=ovr))['aux']
        # 2) SH coefficients: linear least squares on the stored Prfo (decoder's own SHPOcal)
        sh = {}
        for ph in phases:
            p = ph.name
            st = stored[p][0]
            for (L, N) in terms[p]:
                sh[f'{p}__C({L},{N})'] = 0.0
            m = np.isfinite(st['Prfo']) & np.isfinite(st['pos'])
            if not present[p] or m.sum() <= len(terms[p]):
                continue
            hkl = getattr(dec, f'_hkl_{p}')
            av = torch.tensor(float(r['a_1'] if p == 'alpha' else r[f'a_{PH.index(p)}']))
            cv = torch.tensor(float(r['c_1'])) if p == 'alpha' else av
            G = reciprocal_metric(av, av, cv, torch.tensor(90.0), torch.tensor(90.0),
                                  torch.tensor(120.0 if p == 'alpha' else 90.0))
            pos = aux[p]['two_theta_0_deg']
            B = np.column_stack([
                (sh_po_factor(hkl, ph.laue, G, pos, [t], [torch.tensor(1.0)], goniometer=dec.goniometer) - 1).numpy()
                for t in terms[p]])
            C, *_ = np.linalg.lstsq(B[m], st['Prfo'][m] - 1.0, rcond=None)
            for (L, N), c in zip(terms[p], C):
                sh[f'{p}__C({L},{N})'] = float(c)
        with torch.no_grad():
            aux_sh = dec(latent_for(r, mx, zero, dx, dy, sh=sh))['aux']
        shs[i] = sh
        # 3) compare
        ratios = []
        for p in PH:
            if not present[p]:
                continue
            st = stored[p][0]
            A_ = {q: aux[p][q].numpy() for q in ('d', 'two_theta_0_deg', 'sig_cdeg2', 'gam_cdeg', 'icorr',
                                                    'multiplicity', 'lorentz', 'polarization')}
            tex = aux_sh[p]['texture_factor'].numpy()
            for (hkl, suf), j in zip(cols[p], rows[p]):
                if not np.isfinite(st['pos'][j]):
                    continue
                rec = dict(run=run, csv_row=i, GE_filenumber=int(r.GE_filenumber), phase=p, cell_source=cell_src,
                           h=hkl[0], k=hkl[1], l=hkl[2], multiplicity=int(A_['multiplicity'][j]),
                           d_gsas2=st['d'][j], d_decoder=A_['d'][j],
                           pos_gsas2=st['pos'][j], pos_decoder=A_['two_theta_0_deg'][j],
                           sig_gsas2=st['sig'][j], sig_decoder=A_['sig_cdeg2'][j],
                           gam_gsas2=st['gam'][j], gam_decoder=A_['gam_cdeg'][j],
                           prfo_gsas2=st['Prfo'][j], prfo_decoder_sh=tex[j],
                           icorr_gsas2=st['Icorr'][j], icorr_decoder=A_['icorr'][j])
                recs.append(rec)
                ratios.append(st['Icorr'][j] / A_['icorr'][j])
        frames.append(dict(run=run, csv_row=i, GE_filenumber=int(r.GE_filenumber),
                           summed_image=bool(r.summed_image), cell_source=cell_src,
                           stored_vs_list_cell_ppm=1e6 * cell_dev, hist_scale=float(np.median(ratios)) if ratios else np.nan,
                           n_reflections=len(ratios), rwp_reported=float(r.Rwp) / 100 if 'Rwp' in r else np.nan,
                           **{f'wt_{p}': float(r[f'WgtFrac_{k}']) for k, p in enumerate(PH)}, **sh))
        if i % 100 == 0:
            print(f'    {i + 1}/{len(df)}  ({time.time() - t0:.0f} s)', flush=True)
    R = pd.DataFrame(recs)
    F = pd.DataFrame(frames)
    hs = R.merge(F[['csv_row', 'hist_scale']], on='csv_row')
    R['icorr_ratio_dev'] = (hs.icorr_gsas2 / hs.icorr_decoder / hs.hist_scale - 1).abs().to_numpy()
    G = dict(run=run, zero_deg=zero, displace_x_um=dx, displace_y_um=dy, max_residual_deg=geo_res,
             size_lgmix=mx['Size'], mustrain_lgmix=mx['Mustrain'], n_refinements=len(df))
    return R, F, G, df


def deviations(R):
    """relative deviations per reflection (absolute for the position, in degrees)."""
    rel = lambda x, y: (x - y).abs() / y.abs()
    st = R.cell_source == 'stored' if 'cell_source' in R else pd.Series(True, index=R.index)
    return pd.DataFrame({
        'd-spacing': rel(R.d_decoder, R.d_gsas2),
        'position 2θ': (R.pos_decoder - R.pos_gsas2).abs(),
        'Gaussian σ²': rel(R.sig_decoder, R.sig_gsas2),
        'Lorentzian γ': rel(R.gam_decoder, R.gam_gsas2),
        'texture $P_o$ (SH)': rel(R.prfo_decoder_sh, R.prfo_gsas2),
        'm·L·P·V* (Icorr)': R.icorr_ratio_dev,
    })[st]


# test B (GSAS-II)
def import_g2():
    if paths is not None and getattr(paths, 'GSAS2_ENV', ''):
        _sys.path.insert(0, str(paths.GSAS2_ENV))
    try:
        import GSASIIscriptable as G2sc
    except ImportError:
        from GSASII import GSASIIscriptable as G2sc
    with contextlib.redirect_stdout(None):
        G2sc.SetPrintLevel('none')
    return G2sc


def g2_project(G2sc, tmp, instprm):
    gpx = G2sc.G2Project(newgpx=str(Path(tmp) / 'refined.gpx'))
    for p in PH:
        gpx.add_phase(str(paths.CIF[p]), phasename=p, fmthint='CIF')
    gpx.add_simulated_powder_histogram('Refined', iparams=str(instprm), Tmin=float(TTH_GRID[0]),
                                       Tmax=float(TTH_GRID[-1]), Npoints=len(TTH_GRID), ibank=1,
                                       phases=gpx.phases(), scale=1000.)
    x = np.asarray(gpx.histogram(0).getdata('x'), float)
    if np.abs(x - TTH_GRID).max() > 1e-9:
        raise RuntimeError('GSAS-II grid != TTH_GRID')
    gpx.histogram(0).data['Sample Parameters']['Gonio. radius'] = 200.0
    gpx.set_Controls('cycles', 0)
    return gpx


def g2_pattern(gpx, r, sh, mx, zero, dx, dy):
    h = gpx.histogram(0)
    for k, p in enumerate(PH):
        ph = gpx.phase(k)
        hap = ph.data['Histograms'][h.name]
        hap['Scale'] = [max(float(r[f'Scale_{k}']), 1e-12), False]
        ph.setSampleProfile(0, 'size', 'isotropic', float(r[f'Size_{k}']), LGmix=mx['Size'])
        ph.setSampleProfile(0, 'microstrain', 'isotropic', float(r[f'Mustrain_{k}']), LGmix=mx['Mustrain'])
        cell = ph.data['General']['Cell']
        av = float(r['a_1'] if p == 'alpha' else r[f'a_{k}'])
        cell[1], cell[2], cell[3] = av, av, float(r['c_1']) if p == 'alpha' else av
        order = (8, 4, 4)[k]
        coeffs = {kk.split('__')[1]: v for kk, v in sh.items() if kk.startswith(p + '__')}
        hap['Pref.Ori.'] = ['SH', 1.0, False, [0, 0, 1], order, coeffs, [''], 0.1]
        for atom in ph.atoms():
            atom.uiso = UISO
    ip = h.data['Instrument Parameters'][0]
    ip['Zero'][1] = zero
    sp = h.data['Sample Parameters']
    sp['DisplaceX'], sp['DisplaceY'], sp['Scale'] = [dx, False], [dy, False], [1.0, False]
    bkg = h.data['Background'][0]
    bkg[:] = ['chebyschev-1', False, 7] + [0.0] * 7
    with contextlib.redirect_stdout(None):
        gpx.do_refinements(makeBack=False)
    y = np.ma.getdata(h.getdata('ycalc')).copy() - np.ma.getdata(h.getdata('background')).copy()
    refl = {k: np.array(v['RefList']).copy() for k, v in h.reflections().items() if len(v.get('RefList', []))}
    return y, refl


def test_b(df, F, G, inst):
    from xrd_forward import fit_scale_bkg, profile_weights, rwp as rwp_of
    from xrd_forward import cheb_basis_2theta
    G2sc = import_g2()
    run = G['run']
    mx = {'Size': G['size_lgmix'], 'Mustrain': G['mustrain_lgmix']}
    dec = build_ti64_decoder_2theta(instrument=inst, size_mx=mx['Size'], mustrain_mx=mx['Mustrain'])
    basis = cheb_basis_2theta(torch.tensor(TTH_GRID))
    win = torch.tensor((TTH_GRID >= a.window[0]) & (TTH_GRID <= a.window[1]), dtype=torch.float64)
    # observed patterns + per-frame pyFAI zero
    npz = np.load(a.npz or P('REAL_NPZ', 'data/real/real_patterns_2theta.npz'))
    lat_csv = pd.read_csv(a.latents or P('REAL_LATENTS', 'results/predict/real_latents_2theta.csv'),
                          usecols=['folder', 'GE_filenumber'], low_memory=False)
    lat_csv['npz_row'] = np.arange(len(lat_csv))
    npz_row = lat_csv[lat_csv.folder == run].set_index('GE_filenumber').npz_row
    geom = a.geometry
    comp = Path(a.comparison) if a.comparison else (P('COMPARISON_SIM', '') if paths else None)
    zcol = 'zero_shift_fitted_rietveld_values_their_instrument'
    zmap = None
    if geom in ('auto', 'pyfai') and comp and Path(comp).exists():
        C = pd.read_csv(comp)
        if zcol in C:
            zmap = C.set_index('row')[zcol]
            geom = 'pyfai'
    if geom in ('auto', 'pyfai') and zmap is None:
        if geom == 'pyfai':
            raise SystemExit(f'--geometry pyfai needs {comp} (compare_with_rietveld.py)')
        geom = 'reference'
    print(f'{run}: test B with GSAS-II, geometry = {geom}', flush=True)
    sel = F[F.summed_image].iloc[::a.every]
    out_f, out_r, example = [], [], {}
    with tempfile.TemporaryDirectory() as tmp:
        gpx = g2_project(G2sc, tmp, a.instprm or P('INSTPRM_REF', ''))
        t0 = time.time()
        for n_done, (_, fr) in enumerate(sel.iterrows()):
            r = df.loc[fr.csv_row]
            sh = {k: fr[k] for k in fr.index if '__C(' in k}
            jr = int(npz_row.get(int(r.GE_filenumber), -1)) if int(r.GE_filenumber) in npz_row.index else -1
            if geom == 'pyfai':
                if jr < 0 or jr not in zmap.index:
                    continue
                zero, dx, dy = float(zmap.loc[jr]), 0.0, 0.0
            else:
                zero, dx, dy = G['zero_deg'], G['displace_x_um'], G['displace_y_um']
            y_g2, refl = g2_pattern(gpx, r, sh, mx, zero, dx, dy)
            with torch.no_grad():
                o = dec(latent_for(r, mx, zero, dx, dy, sh=sh))
            y_dec = o['peaks_only'].numpy()
            rec = dict(csv_row=int(fr.csv_row), npz_row=jr, geometry=geom, zero_used=zero,
                       max_abs_dy_over_max=float(np.abs(y_dec - y_g2).max() / np.abs(y_g2).max()),
                       abs_scale_ratio=float((y_dec * y_g2).sum() / (y_g2 * y_g2).sum()))
            if jr >= 0:
                yo = torch.tensor(npz['I'][jr], dtype=torch.float64)[None]
                w = profile_weights(yo, esd=torch.tensor(npz['sigma'][jr], dtype=torch.float64)[None]) * win
                fits = {}
                for tag, y in (('gsas2', y_g2), ('decoder', y_dec)):
                    yc, _ = fit_scale_bkg(torch.tensor(y)[None], yo, w, basis)
                    rec[f'rwp_{tag}'] = float(rwp_of(yc, yo, w))
                    fits[tag] = yc[0].numpy()
                rec['abs_drwp'] = abs(rec['rwp_gsas2'] - rec['rwp_decoder'])
                example[int(fr.csv_row)] = dict(y_obs=npz['I'][jr], sigma=npz['sigma'][jr], y_gsas2=y_g2,
                                                y_decoder=y_dec, fit_gsas2=fits['gsas2'], fit_decoder=fits['decoder'])
            out_f.append(rec)
            # GSAS-II's recomputed reflection list vs the decoder's
            for k, p in enumerate(PH):
                if p not in refl or float(r[f'WgtFrac_{k}']) <= a.present:
                    continue
                A_ = o['aux'][p]
                hk = getattr(dec, f'_hkl_{p}').numpy()
                L = refl[p]
                js = map_rows(hk, [tuple(int(v) for v in x[:3]) for x in L], HEXA[p])
                for x, j in zip(L, js):
                    out_r.append(dict(run=run, csv_row=int(fr.csv_row), phase=p, h=int(x[0]), k=int(x[1]), l=int(x[2]),
                                      in_list_decoder=float(A_['in_list'][j]),
                                      pos_gsas2=x[5], pos_decoder=float(A_['two_theta_0_deg'][j]),
                                      sig_gsas2=x[6], sig_decoder=float(A_['sig_cdeg2'][j]),
                                      gam_gsas2=x[7], gam_decoder=float(A_['gam_cdeg'][j]),
                                      fcsq_gsas2=x[9], fcsq_decoder=float(A_['f_sq'][j]),
                                      icorr_gsas2=x[11], icorr_decoder=float(A_['icorr'][j]),
                                      prfo_gsas2=x[12], prfo_decoder=float(A_['texture_factor'][j])))
            if n_done % 20 == 0:
                print(f'    GSAS-II {n_done + 1}/{len(sel)}  ({time.time() - t0:.0f} s)', flush=True)
    Fb = pd.DataFrame(out_f)
    Fb.insert(0, 'run', run)
    return Fb, pd.DataFrame(out_r), example


# summary, table, figure
def q(s, p):
    s = pd.Series(s).dropna()
    return float(np.nanpercentile(s, p)) if len(s) else np.nan


def summarize(R, F, Rb):
    D = deviations(R)
    lines, tab = [], []
    lines.append(f'TEST A -- per reflection, decoder vs GSAS-II\'s stored output: {len(D):,} reflections scored, '
                 f'{F[F.cell_source == "stored"].shape[0] if "cell_source" in F else len(F)} refinements of '
                 f'{R.run.nunique()} run(s), phases > {a.present:.0%} wt')
    if 'cell_source' in F:
        lc = F[F.cell_source != 'stored']
        lines.append(f'{len(lc)} refinements store a reflection list evaluated at a cell {lc.stored_vs_list_cell_ppm.min():.2g}-'
                     f'{lc.stored_vs_list_cell_ppm.max():.2g} ppm from the stored cell (self-consistent list, written before the '
                     f'last shift of a non-converged cycle, so its widths and scales also belong to other parameters): not scored. '
                     f'At the list\'s own cell their positions agree like the rest (per_reflection.csv, cell_source).')
    lines.append(f'{"quantity":32s}{"median":>12s}{"95%":>12s}{"max":>12s}')
    for c in D:
        lines.append(f'{c:32s}{q(D[c], 50):12.2e}{q(D[c], 95):12.2e}{q(D[c], 100):12.2e}')
        tab.append((c, 'A', q(D[c], 50), q(D[c], 100)))
    if 'max_abs_dy_over_max' in F:
        Fb = F.dropna(subset=['max_abs_dy_over_max'])
        lines.append(f'\nTEST B -- full pattern, GSAS-II recomputed at the refined values: {len(Fb)} frames')
        for c, lbl in (('max_abs_dy_over_max', 'max|y_dec - y_G2| / max y_G2'), ('abs_drwp', '|Rwp_dec - Rwp_G2|'),
                       ('rwp_gsas2', 'Rwp, GSAS-II'), ('rwp_decoder', 'Rwp, decoder')):
            if c in Fb:
                lines.append(f'{lbl:32s}{q(Fb[c], 50):12.2e}{q(Fb[c], 95):12.2e}{q(Fb[c], 100):12.2e}')
        tab.append(('Pattern, $\\max|y_\\mathrm{dec}-y_\\mathrm{G2}|/\\max y_\\mathrm{G2}$', 'B',
                    q(Fb.max_abs_dy_over_max, 50), q(Fb.max_abs_dy_over_max, 100)))
        if 'abs_drwp' in Fb:
            tab.append(('$|\\Delta R_\\mathrm{wp}|$ on the measured pattern', 'B', q(Fb.abs_drwp, 50), q(Fb.abs_drwp, 100)))
    if Rb is not None and len(Rb):
        rel = lambda x, y: ((Rb[x] - Rb[y]).abs() / Rb[y].abs())
        lines.append(f'\nTEST B -- GSAS-II\'s recomputed reflection list vs decoder ({len(Rb):,} reflections; '
                     f'decoder in_list for {Rb.in_list_decoder.mean():.1%})')
        for nm, x, y in (('|F|^2', 'fcsq_decoder', 'fcsq_gsas2'), ('Icorr (incl. Vst, Lorentz)', 'icorr_decoder', 'icorr_gsas2'),
                         ('texture factor', 'prfo_decoder', 'prfo_gsas2'), ('sig', 'sig_decoder', 'sig_gsas2'),
                         ('gam', 'gam_decoder', 'gam_gsas2')):
            v = rel(x, y)
            lines.append(f'{nm:32s}{q(v, 50):12.2e}{q(v, 95):12.2e}{q(v, 100):12.2e}')
        v = (Rb.pos_decoder - Rb.pos_gsas2).abs()
        lines.append(f'{"position (deg)":32s}{q(v, 50):12.2e}{q(v, 95):12.2e}{q(v, 100):12.2e}')
        tab.insert(len(D.columns), ('Structure factor $|F|^2$ (GSAS-II recomputed)', 'B', q(rel('fcsq_decoder', 'fcsq_gsas2'), 50),
                                    q(rel('fcsq_decoder', 'fcsq_gsas2'), 100)))
    (OUT / 'summary.txt').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))
    # LaTeX table
    names = {'d-spacing': '$d$-spacing', 'position 2θ': 'Peak position $2\\theta$ (deg, absolute)',
             'Gaussian σ²': 'Gaussian variance $\\sigma^2$', 'Lorentzian γ': 'Lorentzian FWHM $\\gamma$',
             'texture $P_o$ (SH)': 'Texture factor $P_\\mathrm{o}$ (SH coefficients refitted)',
             'm·L·P·V* (Icorr)': 'Intensity factors $m\\,L\\,P\\,V^*$'}
    fmt = lambda v: '--' if not np.isfinite(v) else (f'${v:.1e}'.replace('e-0', '\\times10^{-').replace('e-', '\\times10^{-') + '}$'
                                                     if v > 0 else '$0$')
    T = ['\\begin{tabular}{lcc}', '\\toprule', ' & Median & Maximum \\\\', '\\midrule']
    T += [f'{names.get(n, n)} & {fmt(md)} & {fmt(mx)} \\\\' for n, _, md, mx in tab]
    T += ['\\bottomrule', '\\end{tabular}']
    (OUT / 'table_decoder_vs_gsas2.tex').write_text('\n'.join(T) + '\n')


def figure(R, F, example, example_run=None):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib as mpl
    import matplotlib.pyplot as plt
    MM = 1 / 25.4
    mpl.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Helvetica', 'Liberation Sans', 'DejaVu Sans'],
                         'svg.fonttype': 'none', 'pdf.fonttype': 42, 'font.size': 7, 'axes.labelsize': 7,
                         'xtick.labelsize': 6, 'ytick.labelsize': 6, 'legend.fontsize': 6, 'axes.linewidth': 0.6,
                         'xtick.major.width': 0.6, 'ytick.major.width': 0.6, 'xtick.major.size': 2.5,
                         'ytick.major.size': 2.5, 'axes.spines.right': False, 'axes.spines.top': False,
                         'legend.frameon': False, 'mathtext.default': 'regular'})
    REF, ENC, GREY, BAND = '#272727', '#0F4D92', '#767676', '#9DB8D9'
    have_b = bool('rwp_gsas2' in F and F.rwp_gsas2.notna().any() and example)
    if have_b:
        fig = plt.figure(figsize=(183 * MM, 68 * MM))
        gs = fig.add_gridspec(1, 3, width_ratios=[2.0, 1.0, 1.2], wspace=0.62)
    else:                                   # test A only: the per-reflection panel alone
        fig = plt.figure(figsize=(95 * MM, 62 * MM))
        gs = fig.add_gridspec(1, 3, width_ratios=[0.001, 0.001, 1])
    lab = lambda ax, s, dx=-0.12: ax.text(dx, 1.03, s, transform=ax.transAxes, fontsize=8, fontweight='bold',
                                          va='bottom', ha='left')
    # a: one frame
    if have_b:
        Fb = F.dropna(subset=['abs_drwp'])
        Fr = Fb[Fb.run == example_run] if example_run is not None else Fb
        Fr = Fr[Fr.csv_row.isin(list(example))]
        row = a.example_row if a.example_row is not None else \
            int(Fr.iloc[(Fr.abs_drwp - Fb.abs_drwp.median()).abs().argsort().iloc[0]].csv_row)
        ex = example[row]
        np.savez(OUT / 'patterns_example.npz', tth=TTH_GRID, csv_row=row, run=str(example_run), **ex)
        inner = gs[0].subgridspec(3, 1, height_ratios=[3, 1, 1], hspace=0.08)
        ax = fig.add_subplot(inner[0])
        m = (TTH_GRID >= a.window[0]) & (TTH_GRID <= a.window[1])
        ax.plot(TTH_GRID[m], ex['y_obs'][m], 'o', ms=0.8, mew=0, color=GREY, label='Observed')
        ax.plot(TTH_GRID[m], ex['fit_gsas2'][m], color=REF, lw=0.9, label='GSAS-II')
        ax.plot(TTH_GRID[m], ex['fit_decoder'][m], color=ENC, lw=0.8, ls=(0, (3, 2)), label='Decoder')
        fr = Fr[Fr.csv_row == row].iloc[0]
        ax.set_title(f'{example_run}, GE file {int(fr.GE_filenumber)} (refined values, both models)', loc='left', fontsize=6)
        ax.text(0.99, 0.95, f'$R_{{wp}}$: GSAS-II {fr.rwp_gsas2:.6f}\ndecoder {fr.rwp_decoder:.6f}',
                transform=ax.transAxes, ha='right', va='top', fontsize=6)
        ax.set_ylabel('Intensity (normalized)'); ax.tick_params(labelbottom=False)
        ax.legend(loc='upper left', ncol=1, handlelength=1.6, borderaxespad=0.1)
        ax.set_xlim(TTH_GRID[m][0], TTH_GRID[m][-1])
        lab(ax, 'a', -0.1)
        ax2 = fig.add_subplot(inner[1], sharex=ax)
        sg = np.clip(ex['sigma'][m], 1e-12, None)
        ax2.plot(TTH_GRID[m], (ex['y_obs'][m] - ex['fit_gsas2'][m]) / sg, color=REF, lw=0.4)
        ax2.axhline(0, color=GREY, lw=0.4); ax2.set_ylabel('obs − G2\n(σ)', fontsize=6)
        ax2.tick_params(labelbottom=False)
        ax3 = fig.add_subplot(inner[2], sharex=ax)
        dd = (ex['y_decoder'] - ex['y_gsas2']) / np.abs(ex['y_gsas2']).max()
        ax3.plot(TTH_GRID[m], dd[m] * 1e6, color=ENC, lw=0.5)
        ax3.axhline(0, color=GREY, lw=0.4)
        ax3.set_ylabel('dec − G2\n($10^{-6}$ max)', fontsize=6); ax3.set_xlabel('2θ (°)')
        fig.align_ylabels([ax, ax2, ax3])
        # b: Rwp parity
        ax = fig.add_subplot(gs[1])
        lo, hi = np.nanmin(Fb[['rwp_gsas2', 'rwp_decoder']].to_numpy()), np.nanmax(Fb[['rwp_gsas2', 'rwp_decoder']].to_numpy())
        pad = 0.05 * (hi - lo)
        ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad], color=GREY, lw=0.5)
        ax.plot(Fb.rwp_gsas2, Fb.rwp_decoder, 'o', ms=1.8, mew=0, color=ENC, alpha=0.7)
        ax.set_xlim(lo - pad, hi + pad); ax.set_ylim(lo - pad, hi + pad); ax.set_aspect('equal')
        ax.set_xlabel('$R_{wp}$, GSAS-II'); ax.set_ylabel('$R_{wp}$, decoder')
        ax.text(0.04, 0.96, f'{len(Fb)} frames, {Fb.run.nunique()} run(s)\nmax |Δ$R_{{wp}}$| {Fb.abs_drwp.max():.1e}',
                transform=ax.transAxes, va='top', fontsize=6)
        lab(ax, 'b', -0.32)
    # c: per reflection
    ax = fig.add_subplot(gs[2])
    D = deviations(R)
    cols = list(D.columns)
    FLOOR = 1e-17                            # exact zeros (d-spacing) are drawn here
    data = [np.log10(np.clip(D[c].dropna().to_numpy(), FLOOR, None)) for c in cols]
    ax.boxplot(data, vert=False, widths=0.55, whis=(5, 95), showfliers=False, patch_artist=True,
                    medianprops=dict(color=ENC, lw=1.0), boxprops=dict(facecolor=BAND, lw=0.5),
                    whiskerprops=dict(lw=0.5), capprops=dict(lw=0.5))
    for j, v in enumerate(data, 1):
        ax.plot(v.max(), j, '|', ms=5, mew=0.9, color=REF)
    ax.axvline(np.log10(2.2e-16), color=GREY, lw=0.5, ls=(0, (1, 1.5)))
    ax.axvline(np.log10(6e-8), color=GREY, lw=0.5, ls=(0, (4, 2)))
    ax.set_yticks(range(1, len(cols) + 1), cols, fontsize=6)
    ax.set_ylim(len(cols) + 0.5, -0.2)
    ax.text(np.log10(2.2e-16), 0.05, 'float64\nε', fontsize=5, color=GREY, ha='center', va='bottom')
    ax.text(np.log10(6e-8), 0.05, 'float32\nε', fontsize=5, color=GREY, ha='center', va='bottom')
    xt = np.arange(-17, -1, 3)
    ax.set_xticks(xt, ['0' if t == -17 else f'$10^{{{t}}}$' for t in xt])
    ax.set_xlim(-17.5, -2)
    ax.set_xlabel('|decoder − GSAS-II| / GSAS-II\n(position: |Δ2θ| in degrees)')
    nref = (R[R.cell_source == 'stored'] if 'cell_source' in R else R)
    ax.set_title(f'Per reflection: {len(nref):,} reflections,\n'
                 f'{nref.groupby(["run", "csv_row"]).ngroups} refinements', loc='left', fontsize=6)
    lab(ax, 'c' if have_b else '', -0.62)
    for fmt_ in ('pdf', 'png', 'svg'):
        fig.savefig(OUT / f'fig_decoder_vs_gsas2.{fmt_}', bbox_inches='tight', dpi=300)
    plt.close(fig)
    print(f'wrote {OUT}/fig_decoder_vs_gsas2.{{pdf,png,svg}}')


def main():
    inst = read_instprm(a.instprm) if a.instprm else (
        read_instprm(str(paths.INSTPRM_REF)) if paths is not None and Path(paths.INSTPRM_REF).exists()
        else INSTRUMENT_081723)
    if a.plot_only:
        R = pd.read_csv(OUT / 'per_reflection.csv')
        F = pd.read_csv(OUT / 'per_frame.csv')
        ex = {}
        if (OUT / 'patterns_example.npz').exists():
            z = np.load(OUT / 'patterns_example.npz')
            ex = {int(z['csv_row']): {k: z[k] for k in z.files if k not in ('tth', 'csv_row', 'run')}}
            ex_run = str(z['run'])
            a.example_row = int(z['csv_row']) if a.example_row is None else a.example_row
        Rb = pd.read_csv(OUT / 'gsas2_reflections.csv') if (OUT / 'gsas2_reflections.csv').exists() else None
        summarize(R, F, Rb); figure(R, F, ex, ex_run if ex else None)
        return
    if not a.skip_gsas2:
        try:
            import_g2()
        except Exception as e:
            raise SystemExit(f'GSAS-II not importable ({type(e).__name__}: {e}). Activate the GSAS-II environment '
                             f'(paths.GSAS2_ENV), or run test A alone with --skip-gsas2.')
    Rs, Fs, Gs, Rbs, ex_all = [], [], [], [], {}
    for csv in label_files():
        R, F, G, df = test_a(csv, inst)
        F['run'] = G['run']
        if not a.skip_gsas2:
            Fb, Rb, ex = test_b(df, F, G, inst)
            if len(Fb):
                F = F.merge(Fb.drop(columns=['run']), on='csv_row', how='left')
            Rbs.append(Rb)
            ex_all.update({(G['run'], k): v for k, v in ex.items()})
        Rs.append(R); Fs.append(F); Gs.append(G)
    R, F = pd.concat(Rs, ignore_index=True), pd.concat(Fs, ignore_index=True)
    R.to_csv(OUT / 'per_reflection.csv', index=False)
    F.to_csv(OUT / 'per_frame.csv', index=False)
    pd.DataFrame(Gs).to_csv(OUT / 'geometry.csv', index=False)
    Rb = pd.concat(Rbs, ignore_index=True) if Rbs else None
    if Rb is not None and len(Rb):
        Rb.to_csv(OUT / 'gsas2_reflections.csv', index=False)
    summarize(R, F, Rb)
    # the example shown in panel a comes from the first run that ran test B
    ex_run = F.dropna(subset=['abs_drwp']).run.iloc[0] if 'abs_drwp' in F and F.abs_drwp.notna().any() else None
    ex = {k[1]: v for k, v in ex_all.items() if k[0] == ex_run}
    figure(R, F, ex, ex_run)
    print(f'\nwrote {OUT}/per_reflection.csv, per_frame.csv, geometry.csv, summary.txt, table_decoder_vs_gsas2.tex')


if __name__ == '__main__':
    main()