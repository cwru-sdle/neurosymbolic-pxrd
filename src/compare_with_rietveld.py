#!/usr/bin/env python3
"""
compare_with_rietveld.py -- frame-by-frame comparison against the reference Rietveld refinements.

GSAS-II's reported R_wp for the sequential refinements of Whitney et al. (2025) was
computed on their own 1D integrations, binning, 2-theta range, and weights, and is not
directly comparable to patterns integrated here. This script evaluates both the
reference Rietveld parameters and the encoder's predictions through the same forward
model on our 2000-bin patterns with identical 1/sigma^2 weights and closed-form scale
plus 7-term Chebyshev background (bkg_fit.fit_scale_bkg).

Output R_wp columns (reported over _3to11deg, the 3.0-11.05 deg range refined by
Whitney et al., and over _3to13deg, the full detector integration range):
  - rwp_rietveld_values_their_instrument / _our_instrument:
      Refined phase scales, lattice parameters, microstrains, and per-reflection
      texture factors (Prfo) from Whitney et al., with fixed 1 um Gaussian size and
      U_iso = 0.01 A^2, evaluated under instrument_prm_081723 or our CeO2 profile.
  - rwp_encoder_rietveld_parameter_set_their_instrument / _our_instrument:
      Matched evaluation of the encoder's predicted phase fractions, lattice
      parameters, microstrains, and spherical-harmonic texture with the same fixed
      crystallite size, U_iso, and instrument profile.
  - rwp_encoder_all_27_parameters:
      Unconstrained encoder evaluation with all 27 predicted parameters free.
  - rwp_gsas2_reported_on_their_own_integration:
      R_wp reported in the reference CSVs on their own 1D patterns (for context only).
  - rwp_gsas2_calculated_pattern_on_their_2theta_axis /
    rwp_rietveld_values_our_instrument_no_zero_refit:
      Diagnostics without refitting the ~0.005 deg calibration zero-shift offset
      between the two 2-theta integrations.

Usage:
    python src/compare_with_rietveld.py
    python src/compare_with_rietveld.py \\
        --predictions results/adapt_vw/adapt_vw_fixrietveld_predictions_per_frame.csv \\
        --name adapted_encoder
    python src/compare_with_rietveld.py --folders V5-1_insitu --limit 50
    python src/compare_with_rietveld.py --summarize-only
"""
from __future__ import annotations

import argparse, builtins, glob, math, re, time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import paths
from xrd_forward import Batched2ThetaForward, profile_weights
from xrd_decoder_model import INSTRUMENT_081723, INSTRUMENT_CEO2_PYFAI
from xrd_targets import LATENT_SPEC, TTH_GRID
from bkg_fit import cheb_basis_2theta, fit_scale_bkg, peaks_only, rwp as rwp_of

PHASES = ('steel', 'alpha', 'beta')            # label index 0, 1, 2
B_CIF = 8 * math.pi ** 2 * 0.01                # Uiso 0.01 in all three CIFs
SIZE_REF = 1.0e4                               # Angstrom: reference held Size at 1 um
CONST = 9.0e-2 / (math.pi * 200.0)             # GSAS-II displacement constant, R = 200 mm
# Descriptive names for the output columns. Internally the script uses short
# keys; everything written to the CSV or printed uses these.
RENAME = {
    'rwp_gsas': 'rwp_gsas2_reported_on_their_own_integration',
    'rwp_fit_esd': 'rwp_encoder_from_predict_real',
    'rwp_enc': 'rwp_encoder_all_27_parameters',
    'rwp_enc_fixref_gsasinst_z': 'rwp_encoder_rietveld_parameter_set_their_instrument',
    'rwp_enc_fixref_ours_z': 'rwp_encoder_rietveld_parameter_set_our_instrument',
    'rwp_ref_gsasinst_z': 'rwp_rietveld_values_their_instrument',
    'rwp_ref_ours_z': 'rwp_rietveld_values_our_instrument',
    'rwp_ref_ours': 'rwp_rietveld_values_our_instrument_no_zero_refit',
    'rwp_ref_gsas': 'rwp_gsas2_calculated_pattern_on_their_2theta_axis',
    'zero_gsasinst': 'zero_shift_fitted_rietveld_values_their_instrument',
    'zero_ours': 'zero_shift_fitted_rietveld_values_our_instrument',
    'zero_enc_fixref_gsasinst': 'zero_shift_fitted_encoder_their_instrument',
    'zero_enc_fixref_ours': 'zero_shift_fitted_encoder_our_instrument',
    'single_frame_label': 'rietveld_row_is_a_single_frame_not_the_summed_image',
    'sfrac_steel': 'rietveld_scale_fraction_steel',
    'sfrac_alpha': 'rietveld_scale_fraction_alpha',
    'sfrac_beta': 'rietveld_scale_fraction_beta',
    'gsas_zero': 'gsas2_zero_shift_deg',
    'gsas_dx': 'gsas2_displace_x_um',
    'gsas_dy': 'gsas2_displace_y_um',
    'gsas_pos_resid': 'gsas2_peak_positions_reproduced_to_deg',
    'gsas_dpos_med': 'gsas2_peak_positions_minus_bragg_deg',
    'bad_prfo': 'n_nonphysical_texture_factors',
}


def rename_columns(df):
    """Short keys -> descriptive names; window suffix _win -> _3to11deg, _full -> _3to13deg."""
    out = {}
    for c in df.columns:
        base, suf = c, ''
        for s_old, s_new in (('_win', '_3to11deg'), ('_full', '_3to13deg')):
            if c.endswith(s_old):
                base, suf = c[:-len(s_old)], s_new
        out[c] = RENAME.get(base, base) + suf
    return df.rename(columns=out)


PRESENT = 0.02                                 # scale fraction above which a phase counts as present


def load_labels(folder: str, labels_dir: Path) -> pd.DataFrame:
    """Load the reference CSV for one run (one row per GE file, matching integrate_real.py)."""
    for c in sorted(glob.glob(str(labels_dir / '*.csv'))):
        stem = Path(c).stem
        cut = stem.lower().find('_seq_int1')
        if cut != -1 and stem[:cut].lower() == folder.lower():
            df = pd.read_csv(c).dropna(subset=['WgtFrac_0', 'WgtFrac_1', 'WgtFrac_2'])
            df['GE_filenumber'] = df['GE_filenumber'].astype(int)
            n = df.groupby('GE_filenumber').size()
            last = df.groupby('GE_filenumber').tail(1).set_index('GE_filenumber', drop=False).copy()
            # Whitney et al. integrated single frames where kinetics were fast;
            # those GE files have several rows, and the last one describes one
            # frame, not the summed image our pattern comes from.
            last['n_label_rows'] = n.reindex(last.index).values
            return last
    raise FileNotFoundError(f'no *_seq_int1*.csv for {folder} in {labels_dir}')


def refl_columns(df: pd.DataFrame, k: int):
    """Return [(hkl, pos_col, prfo_col)] for phase k in a reference CSV."""
    out = []
    for c in df.columns:
        m = re.match(rf'Prfo_{k}:\s*\[(.*)\]', c)
        if m:
            hkl = tuple(int(v) for v in m.group(1).split(','))
            out.append((hkl, f'pos_{k}:[{m.group(1)}]', c))
    return out


def hkl_key(hkl, hexagonal: bool):
    h, k, l = hkl
    return (h * h + h * k + k * k, abs(l)) if hexagonal else (h * h + k * k + l * l,)


def map_rows(dec_hkl: np.ndarray, lados_hkl, hexagonal: bool):
    """Match each reference reflection to its row index in the decoder hkl table,
    falling back to the d-spacing invariant when equivalent hexagonal indices differ."""
    rows = []
    dec = [tuple(int(v) for v in r) for r in dec_hkl]
    keys = [hkl_key(r, hexagonal) for r in dec]
    for h in lados_hkl:
        if h in dec:
            rows.append(dec.index(h))
            continue
        cand = [i for i, kk in enumerate(keys) if kk == hkl_key(h, hexagonal)]
        if len(cand) != 1:
            raise ValueError(f'cannot match reflection {h} to the decoder table')
        rows.append(cand[0])
    return rows


def bragg_deg(hkl, a, c, wl, hexagonal):
    h, k, l = hkl
    inv_d2 = (4.0 / 3.0 * (h * h + h * k + k * k) / a ** 2 + l * l / c ** 2) if hexagonal \
        else (h * h + k * k + l * l) / a ** 2
    return np.degrees(2.0 * np.arcsin(wl * np.sqrt(inv_d2) / 2.0))


def fit_zero(fm, lat, yo, w, basis, lo=-0.04, hi=0.04, step=0.005):
    """Zero shift (deg) that minimises the windowed R_wp, per frame: a grid
    over [lo, hi] and a parabola through the best point and its neighbours.
    Everything else in `lat` stays as given (scale + background in closed
    form at every trial). The zero shift only places the pattern on our
    2-theta axis -- it describes the calibration, not the specimen."""
    zs = torch.arange(lo, hi + 1e-12, step, dtype=torch.float64, device=yo.device)
    B = yo.shape[0]
    R = []
    for z in zs:
        pk = peaks_only(fm, dict(lat, zero_shift=z.expand(B)))
        yf, _ = fit_scale_bkg(pk, yo, w, basis)
        R.append(rwp_of(yf, yo, w))
    R = torch.stack(R, 1)                                   # (B, nz)
    j = R.argmin(1).clamp(1, len(zs) - 2)
    r0, r1, r2 = (R.gather(1, (j + o).unsqueeze(1)).squeeze(1) for o in (-1, 0, 1))
    den = r0 - 2 * r1 + r2
    off = torch.where(den > 0, 0.5 * (r0 - r2) / den, torch.zeros_like(den)).clamp(-1, 1)
    return zs[j] + off * step


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[1])
    ap.add_argument('--npz', default=str(paths.REAL_NPZ))
    ap.add_argument('--predictions', default=str(paths.REAL_LATENTS),
                    help='per-frame predictions to score (predict_real.py or adapt_vw.py output)')
    ap.add_argument('--name', default='simulation_trained_encoder',
                    help='name of this set of predictions = the output sub-folder')
    ap.add_argument('--labels', default=str(paths.LABELS))
    ap.add_argument('--out-dir', default=None, help='default: results/comparison_with_rietveld/<name>')
    ap.add_argument('--window', type=float, nargs=2, default=(3.0, 11.05),
                    help='2-theta window of the matched comparison (deg)')
    ap.add_argument('--folders', nargs='*', default=None)
    ap.add_argument('--limit', type=int, default=None, help='first N frames per folder (testing)')
    ap.add_argument('--batch', type=int, default=64)
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    ap.add_argument('--summarize-only', action='store_true',
                    help='re-print the summary of an existing per_frame.csv (no computation)')
    a = ap.parse_args()
    a.latents = a.predictions
    a.out_dir = a.out_dir or str(paths.COMPARISON / a.name)
    if a.summarize_only:
        f = Path(a.out_dir) / 'per_frame.csv'
        df = rename_columns(pd.read_csv(f))
        df.to_csv(f, index=False)
        summarize(df, a.window, Path(a.out_dir) / 'summary.txt')
        return
    dev = torch.device(a.device)

    d = np.load(a.npz)
    if 'tth' not in d.files or np.abs(d['tth'] - TTH_GRID).max() > 1e-6:
        raise SystemExit(f'{a.npz} is not on TTH_GRID (re-integrate with integrate_real.py)')
    meta = pd.read_csv(a.latents)
    if len(meta) != len(d['I']):
        raise SystemExit(f'{a.latents}: {len(meta)} rows, npz has {len(d["I"])} patterns')
    meta['row'] = np.arange(len(meta))
    if a.folders:
        meta = meta[meta.folder.isin(a.folders)]
    if a.limit:
        meta = meta.groupby('folder').head(a.limit)

    # decoders: encoder's (as trained), reference in our model, reference in GSAS-II's
    fm_enc = Batched2ThetaForward().to(dev)
    fm_ours = Batched2ThetaForward(instrument=INSTRUMENT_CEO2_PYFAI, size_mx=0.0, mustrain_mx=0.0).to(dev)
    fm_gsas = Batched2ThetaForward(instrument=INSTRUMENT_081723, size_mx=0.0, mustrain_mx=0.0).to(dev)
    dec = fm_ours.decoder
    tth = dec.two_theta_grid.cpu().numpy()
    basis = cheb_basis_2theta(dec.two_theta_grid)
    win = torch.tensor((tth >= a.window[0]) & (tth <= a.window[1]), dtype=torch.float64, device=dev)
    hexa = {'steel': False, 'alpha': True, 'beta': False}
    n_rows = {p: getattr(dec, f'_hkl_{p}').shape[0] for p in PHASES}

    # assemble reference latents per frame
    recs, cache = [], {}
    for folder, grp in meta.groupby('folder', sort=False):
        lab = load_labels(folder, Path(a.labels))
        if folder not in cache:
            cols = {k: refl_columns(lab, k) for k in range(3)}
            rows = {k: map_rows(getattr(dec, f'_hkl_{p}').cpu().numpy(), [c[0] for c in cols[k]], hexa[p])
                    for k, p in enumerate(PHASES)}
            cache[folder] = (cols, rows)
        cols, rows = cache[folder]
        for _, m in grp.iterrows():
            ge = int(m.GE_filenumber)
            if ge not in lab.index:
                continue
            r = lab.loc[ge]
            scale = np.array([float(r[f'Scale_{k}']) for k in range(3)])
            sfrac = scale / scale.sum()
            rec = dict(row=int(m.row), folder=folder, GE_filenumber=ge,
                       a=[float(r.a_0), float(r.a_1), float(r.a_2)], c=float(r.c_1),
                       scale=np.clip(scale, 1e-12, None), sfrac=sfrac,
                       mustrain=[float(r[f'Mustrain_{k}']) * 1e-6 for k in range(3)],
                       tex={}, bad_prfo=0, pos_obs=[], pos_hkl=[],
                       single_frame_label=bool(r['n_label_rows'] > 1))
            for k, p in enumerate(PHASES):
                t = np.ones(n_rows[p])
                if sfrac[k] > 1e-6:
                    for (hkl, pc, fc), i in zip(cols[k], rows[k]):
                        v = float(r[fc])
                        if not np.isfinite(v) or v <= 0 or v > 50:
                            rec['bad_prfo'] += int(sfrac[k] > PRESENT)
                            continue
                        t[i] = v
                        if sfrac[k] > PRESENT and np.isfinite(float(r[pc])):
                            rec['pos_obs'].append(float(r[pc]))
                            rec['pos_hkl'].append((k, hkl))
                rec['tex'][p] = t
            recs.append(rec)
    print(f'{len(recs)} frames matched to reference rows '
          f'({meta.folder.nunique()} runs); window {a.window[0]}-{a.window[1]} deg')

    # fit zero shift and displacement to stored GSAS-II peak positions
    wl = INSTRUMENT_081723['Lam']
    for rec in recs:
        y, X = [], []
        for pos, (k, hkl) in zip(rec['pos_obs'], rec['pos_hkl']):
            b = bragg_deg(hkl, rec['a'][k], rec['c'] if k == 1 else rec['a'][k], wl, k == 1)
            rb = math.radians(b)
            y.append(pos - b)
            X.append([1.0, -CONST * math.cos(rb), -CONST * math.sin(rb)])
        y, X = np.array(y), np.array(X)
        rec['dpos_med'] = float(np.median(y)) if len(y) else np.nan
        if len(y) >= 4:
            sol, *_ = np.linalg.lstsq(X, y, rcond=None)
            rec['zero'], rec['dx'], rec['dy'] = map(float, sol)
            rec['pos_resid'] = float(np.abs(X @ sol - y).max())
        else:
            rec['zero'] = rec['dx'] = rec['dy'] = 0.0
            rec['pos_resid'] = np.nan

    I = torch.tensor(d['I'], dtype=torch.float64)
    S = torch.tensor(d['sigma'], dtype=torch.float64)
    pcols = {l.key: f'pred__{l.key}' for l in LATENT_SPEC}
    out = []
    t0 = time.time()
    for i in range(0, len(recs), a.batch):
        bt = recs[i:i + a.batch]
        idx = [r['row'] for r in bt]
        yo, sg = I[idx].to(dev), S[idx].to(dev)
        w_full = profile_weights(yo, esd=sg.clamp(min=1e-12))
        w_win = w_full * win
        T = lambda v: torch.tensor(np.asarray(v, dtype=np.float64), device=dev)

        ref = {'steel__lat_a': T([r['a'][0] for r in bt]), 'alpha__lat_a': T([r['a'][1] for r in bt]),
               'alpha__lat_c': T([r['c'] for r in bt]), 'beta__lat_a': T([r['a'][2] for r in bt]),
               'phase_fractions': T([r['scale'] for r in bt])}
        for k, p in enumerate(PHASES):
            ref[f'{p}__crystallite_size'] = T([SIZE_REF] * len(bt))
            ref[f'{p}__microstrain'] = T([r['mustrain'][k] for r in bt])
            ref[f'{p}__b_iso'] = T([B_CIF] * len(bt))
            ref[f'{p}__texture_override'] = T([r['tex'][p] for r in bt])
        ref_g = dict(ref, zero_shift=T([r['zero'] for r in bt]),
                     displace_x=T([r['dx'] for r in bt]), displace_y=T([r['dy'] for r in bt]))

        mrow = meta.set_index('row').loc[idx]
        enc = {k: T(mrow[c].values) for k, c in pcols.items() if c in mrow and not k.startswith('__bkg')}
        enc['phase_fractions'] = T(mrow[['pred__frac_steel', 'pred__frac_alpha', 'pred__frac_beta']].values)

        # The encoder restricted to what the reference refined (Whitney et al.,
        # Sec. II.D): phase fractions, lattice parameters, peak breadth
        # (microstrain) and the SH texture coefficients. Everything else at
        # the reference's fixed values, exactly as in `ref`.
        encr = {k: enc[k] for k in ('steel__lat_a', 'alpha__lat_a', 'alpha__lat_c', 'beta__lat_a',
                                     'phase_fractions')}
        for p in PHASES:
            encr[f'{p}__microstrain'] = enc[f'{p}__microstrain']
            encr[f'{p}__crystallite_size'] = ref[f'{p}__crystallite_size']
            encr[f'{p}__b_iso'] = ref[f'{p}__b_iso']
        encr.update({k: v for k, v in enc.items() if '__C(' in k})       # SH coefficients

        bas = basis.to(dev)
        z_ours = fit_zero(fm_ours, ref, yo, w_win, bas)
        z_gsas = fit_zero(fm_gsas, ref, yo, w_win, bas)
        ze_ours = fit_zero(fm_ours, encr, yo, w_win, bas)
        ze_gsas = fit_zero(fm_gsas, encr, yo, w_win, bas)
        res = {'zero_ours': z_ours.cpu().numpy(), 'zero_gsasinst': z_gsas.cpu().numpy(),
               'zero_enc_fixref_ours': ze_ours.cpu().numpy(),
               'zero_enc_fixref_gsasinst': ze_gsas.cpu().numpy()}
        variants = (('enc', fm_enc, enc),
                    ('ref_ours', fm_ours, ref),
                    ('ref_ours_z', fm_ours, dict(ref, zero_shift=z_ours)),
                    ('ref_gsasinst_z', fm_gsas, dict(ref, zero_shift=z_gsas)),
                    ('ref_gsas', fm_gsas, ref_g),
                    ('enc_fixref_ours_z', fm_ours, dict(encr, zero_shift=ze_ours)),
                    ('enc_fixref_gsasinst_z', fm_gsas, dict(encr, zero_shift=ze_gsas)))
        for name, fm, lat in variants:
            pk = peaks_only(fm, lat)
            for tag, w in (('full', w_full), ('win', w_win)):
                yf, _ = fit_scale_bkg(pk, yo, w, bas)
                res[f'rwp_{name}_{tag}'] = rwp_of(yf, yo, w).cpu().numpy()
        for j, r in enumerate(bt):
            out.append(dict(folder=r['folder'], GE_filenumber=r['GE_filenumber'], row=r['row'],
                            **{k: float(v[j]) for k, v in res.items()},
                            rwp_fit_esd=float(mrow.rwp_fit_esd.values[j]) if 'rwp_fit_esd' in mrow else np.nan,
                            rwp_gsas=float(mrow.rwp_gsas.values[j]) if 'rwp_gsas' in mrow else np.nan,
                            sfrac_steel=r['sfrac'][0], sfrac_alpha=r['sfrac'][1], sfrac_beta=r['sfrac'][2],
                            gsas_zero=r['zero'], gsas_dx=r['dx'], gsas_dy=r['dy'],
                            gsas_pos_resid=r['pos_resid'], gsas_dpos_med=r['dpos_med'],
                            bad_prfo=r['bad_prfo'], single_frame_label=r['single_frame_label']))
        done = min(i + a.batch, len(recs))
        print(f'  {done}/{len(recs)}  ({time.time() - t0:.0f} s)', flush=True)

    df = rename_columns(pd.DataFrame(out))
    od = Path(a.out_dir); od.mkdir(parents=True, exist_ok=True)
    df.to_csv(od / 'per_frame.csv', index=False)
    summarize(df, a.window, od / 'summary.txt')
    print(f'\nwrote {od / "per_frame.csv"} and {od / "summary.txt"}')


def summarize(df: pd.DataFrame, window, summary_file=None):
    _lines = []
    def print(*args, **kw):                         # noqa: A001 -- also collect for summary.txt
        txt = ' '.join(str(x) for x in args)
        _lines.append(txt)
        builtins.print(txt, flush=True)
    _summarize(df, window, print)
    if summary_file is not None:
        Path(summary_file).write_text('\n'.join(_lines) + '\n')


def _summarize(df, window, print):
    """Plain-language summary. All R_wp values below are computed on OUR
    re-integrated patterns with the same weights (1/sigma^2) and the same
    closed-form scale + 7-term background, unless a line says otherwise."""
    lo, hi = window
    W = '_3to11deg'
    med = lambda s: f'{s.median():.4f}  (middle half of frames: {s.quantile(.25):.4f}-{s.quantile(.75):.4f})'
    single = df['rietveld_row_is_a_single_frame_not_the_summed_image'].astype(bool)
    print('\n' + '=' * 100)
    print('DATA')
    print(f'  {len(df)} frames. {int(single.sum())} left out: for those GE files Whitney et al. refined single')
    print('  frames (fast kinetics), so their Rietveld values do not describe our summed image.')
    df = df[~single]
    chk = (df[f'rwp_encoder_all_27_parameters_3to13deg'] - df['rwp_encoder_from_predict_real']).abs()
    if chk.notna().any():
        print(f'  Row alignment check: encoder R_wp recomputed here vs. predict_real.py, max difference '
              f'{chk.max():.1e} ({"OK" if chk.max() < 1e-3 else "MISMATCH - rows misaligned?"})')
    print(f'  Zero shift needed to put the Rietveld values on our 2-theta axis: '
          f'{df.zero_shift_fitted_rietveld_values_their_instrument.median():+.4f} deg (median). '
          f'This is a calibration')
    print('  difference between their integration and ours, not a property of the specimen; it is')
    print('  refitted for every frame, for the Rietveld values and the encoder alike.')
    if df.n_nonphysical_texture_factors.sum():
        print(f'  {int((df.n_nonphysical_texture_factors > 0).sum())} frames had a non-physical texture factor in the Rietveld '
              f'reflection list (set to 1).')

    for suf, label in ((W, f'2-theta {lo}-{hi} deg, the range Whitney et al. refined  <- USE THESE'),
                       ('_3to13deg', 'full 2-theta range 3-13 deg (above ~11 deg the Rietveld refinement '
                                    'never saw the data)')):
        print('\n' + '=' * 100)
        print(f'R_wp, {label}')
        print('=' * 100)
        print('MATCHED COMPARISON. Both use only the parameters Whitney et al. refined -- phase fractions,')
        print('lattice parameters, microstrain, texture -- with everything else at the values they held')
        print('fixed (crystallite size 1 um, Uiso 0.01 A^2, Gaussian broadening). Same forward model,')
        print('same data. The only difference is where the parameter values come from.')
        for inst, key in (("with THEIR instrument profile (their CeO2 calibration)", 'their_instrument'),
                          ("with OUR instrument profile (our CeO2 calibration)", 'our_instrument')):
            r = df[f'rwp_rietveld_values_{key}{suf}']
            e = df[f'rwp_encoder_rietveld_parameter_set_{key}{suf}']
            g = pd.DataFrame({'folder': df.folder, 'r': r, 'e': e}).groupby('folder')
            runs = g.median()[g.size() >= 10]
            print(f'\n  {inst}:')
            print(f'    values from the Rietveld refinement   R_wp {med(r)}')
            print(f'    values predicted by the encoder       R_wp {med(e)}')
            print(f'    -> encoder / Rietveld = {(e / r).median():.3f} (median over frames); encoder fits at '
                  f'least as well in {(e <= r).mean():.0%} of frames and in {int((runs.e <= runs.r).sum())} '
                  f'of {len(runs)} runs')
        print('\nFOR CONTEXT (not matched comparisons):')
        print(f'  encoder with all 27 of its parameters free, as predicted     R_wp '
              f'{med(df[f"rwp_encoder_all_27_parameters{suf}"])}')
        print(f'    (it also sets crystallite size, Uiso and zero shift, which the refinement held fixed)')
        print(f'  R_wp that GSAS-II reported, on Whitney et al.\'s own 1D patterns  R_wp '
              f'{med(df.rwp_gsas2_reported_on_their_own_integration)}')
        print(f'    (different integration, binning, range and weights -- not comparable to the lines above)')
        print(f'  GSAS-II\'s calculated pattern placed on our data unchanged       R_wp '
              f'{med(df[f"rwp_gsas2_calculated_pattern_on_their_2theta_axis{suf}"])}')
        print(f'    (diagnostic only: shows their 2-theta axis is offset from ours)')
        if suf == W:
            g = df.groupby('folder')
            runs = pd.DataFrame({
                'frames': g.size(),
                'Rietveld values': g[f'rwp_rietveld_values_their_instrument{W}'].median(),
                'encoder, same params': g[f'rwp_encoder_rietveld_parameter_set_their_instrument{W}'].median(),
                'encoder, all params': g[f'rwp_encoder_all_27_parameters{W}'].median(),
                'GSAS-II reported (own data)': g.rwp_gsas2_reported_on_their_own_integration.median()})
            print('\n  Median R_wp per run (their instrument profile, refined range):')
            print(runs[runs.frames >= 10].round(4).to_string())


if __name__ == '__main__':
    main()