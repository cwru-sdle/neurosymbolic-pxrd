#!/usr/bin/env python3
"""
predict_real.py -- trained encoder -> latents + reconstructions on real data.

    python predict_real.py <checkpoint.ckpt> [--npz ...] [--meta ...] [--cache ...] [--out-dir ...]

Reads real_patterns_2theta.npz / real_meta_2theta.csv from integrate_real.py (2000 pyFAI
bins over 3-13 deg, solid-angle and polarization corrected, keys tth / I /
sigma). The patterns are used on their own bins; the decoder evaluates on the
same points. Writes:
    real_latents_2theta.csv   one row per frame, latents in physical units,
                              Rwp, and the GSAS-refined values side by side
    real_recon_2theta.npz     tth, observed, calculated, per-frame Rwp

Rwp columns
    rwp_model       network background, scale solved, noise-model weights
    rwp_model_esd   network background, scale solved, 1/sigma^2 weights
    rwp_fit_esd     scale + 7 Chebyshev background in closed form, 1/sigma^2
                    weights -- the paper's one Rwp convention (bkg_fit.py)
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from xrd_data import XRDDataModule
from xrd_model import LitXRDEncoder
from xrd_targets import LATENT_SPEC, PHASES, TTH_GRID
from xrd_forward import rwp, profile_weights
from bkg_fit import cheb_basis_2theta, fit_scale_bkg, peaks_only, rwp as rwp_of

import paths
COUNTS, SGAUSS = 3e6, 1e-4        # fallback; the checkpoint's rwp_counts / rwp_sigma_gauss win
torch.set_grad_enabled(False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('ckpt')
    ap.add_argument('--npz', default=str(paths.REAL_NPZ))
    ap.add_argument('--meta', default=str(paths.REAL_META))
    ap.add_argument('--cache', default=str(paths.CACHE))
    ap.add_argument('--out-dir', default=str(paths.REAL_LATENTS.parent),
                    help='default results/predict/decoder; adapt_vw.py reads it from there')
    ap.add_argument('--batch', type=int, default=64)
    ap.add_argument('--weights', default=None,
                    help='encoder weights saved by adapt_vw.py (<out>_pure.pt); replaces the '
                         'checkpoint\'s encoder. Use with a separate --out-dir.')
    a = ap.parse_args()

    d = np.load(a.npz)
    if 'tth' not in d.files:
        raise SystemExit(f'{a.npz} has no tth axis: it is the old q-resampled file. '
                         f'Re-integrate with integrate_real.py.')
    tth = d['tth'].astype(np.float64)
    if tth.shape != TTH_GRID.shape or np.abs(tth - TTH_GRID).max() > 1e-9:
        raise SystemExit('real patterns are not on TTH_GRID')
    meta = pd.read_csv(a.meta)
    X = torch.tensor(d['I'], dtype=torch.float32).unsqueeze(1)
    SIG = torch.tensor(d['sigma'], dtype=torch.float64)
    assert len(meta) == len(X), 'meta rows != patterns'
    print(f'{len(X)} real patterns, {X.shape[-1]} 2-theta points '
          f'[{tth[0]:.4f}, {tth[-1]:.4f}] deg')

    # The datamodule supplies the grid check and the target standardisation.
    dm = XRDDataModule(a.cache, batch_size=256, num_workers=0, noise=False)
    dm.setup()
    if X.shape[-1] != dm.n_q or np.abs(dm.tth - tth).max() > 1e-9:
        raise SystemExit('2-theta grid mismatch: real data vs training cache')

    model = LitXRDEncoder.load_from_checkpoint(
        a.ckpt, map_location='cpu', tth_grid=dm.tth,
        scalar_mu=dm.mu, scalar_sd=dm.sd, recon_weight=0.5, strict=False).eval()
    if a.weights:
        model.net.load_state_dict(torch.load(a.weights, map_location='cpu'))
        print(f'encoder weights from {a.weights}')
    fm = model.forward_model
    basis = cheb_basis_2theta(fm.two_theta)
    counts = float(model.hparams.get('rwp_counts') or COUNTS)        # training noise model
    sgauss = float(model.hparams.get('rwp_sigma_gauss') or SGAUSS)

    cond = None
    if dm.cond_dim:
        raise SystemExit('this corpus conditions on wavelength; set it explicitly here')

    P, LG, YP, YF, RF = [], [], [], [], []
    for i in range(0, len(X), a.batch):
        sl = slice(i, min(i + a.batch, len(X)))
        p_sc, logits = model(X[sl], cond)
        latent = model.to_latent_dict(p_sc, logits)
        yo = X[sl].squeeze(1).double()
        YP.append(fm(latent, y_obs=yo)['intensity'].double())
        w = profile_weights(yo, esd=SIG[sl].clamp(min=1e-12))
        yf, _ = fit_scale_bkg(peaks_only(fm, latent), yo, w, basis)
        YF.append(yf)
        RF.append(rwp_of(yf, yo, w))
        P.append(p_sc)
        LG.append(logits)
        print(f'  {sl.stop}/{len(X)}', flush=True)
    p_sc, logits = torch.cat(P), torch.cat(LG)
    yp, yf, yo = torch.cat(YP), torch.cat(YF), X.squeeze(1).double()
    r_fit = torch.cat(RF).numpy()

    r_noise = rwp(yp, yo, counts=counts, sigma_gauss=sgauss).numpy()
    r_esd = rwp(yp, yo, esd=SIG.clamp(min=1e-12)).numpy()
    print(f'\nreal-data Rwp  [network bkg, noise model] median {np.median(r_noise):.4f}')
    print(f'real-data Rwp  [network bkg, ESD weights] median {np.median(r_esd):.4f}')
    print(f'real-data Rwp  [fitted bkg, ESD weights]  median {np.median(r_fit):.4f}   <- paper convention')
    if 'Rwp' in meta:
        print(f'GSAS-II refined Rwp (their integration) on the same frames: '
              f'median {meta.Rwp.median() / 100:.4f}')

    # latents back to physical units (softmax for the simplex)
    phys = (p_sc * model.sd + model.mu).numpy()
    for i, l in enumerate(LATENT_SPEC):
        if l.transform == 'log':
            phys[:, i] = np.exp(phys[:, i])
        elif l.positive:
            phys[:, i] = np.clip(phys[:, i], 1e-6, None)
    frac = torch.softmax(logits, dim=-1).numpy()

    out = meta.copy()
    out['rwp_model'] = r_noise
    out['rwp_model_esd'] = r_esd
    out['rwp_fit_esd'] = r_fit
    if 'Rwp' in meta:
        out['rwp_gsas'] = meta.Rwp / 100.0
    for i, l in enumerate(LATENT_SPEC):
        out['pred__' + l.key] = phys[:, i]
    for j, p in enumerate(PHASES):
        out[f'pred__frac_{p}'] = frac[:, j]

    if all(f'Scale_{j}' in out for j in range(3)):
        _s = out[['Scale_0', 'Scale_1', 'Scale_2']].values
        _s = _s / _s.sum(axis=1, keepdims=True)
        for j in range(3):
            out[f'ScaleFrac_{j}'] = _s[:, j]

    # direct comparisons against the refinement, where a column exists
    for pred, ref, lbl in [
        ('pred__frac_steel', 'ScaleFrac_0', 'steel scale frac'),
        ('pred__frac_alpha', 'ScaleFrac_1', 'alpha scale frac'),
        ('pred__frac_beta', 'ScaleFrac_2', 'beta scale frac'),
        ('pred__steel__lat_a', 'a_0', 'steel a'),
        ('pred__alpha__lat_a', 'a_1', 'alpha a'),
        ('pred__alpha__lat_c', 'c_1', 'alpha c'),
        ('pred__beta__lat_a', 'a_2', 'beta a'),
    ]:
        if ref not in out.columns:
            continue
        m = out[ref].notna()
        if m.sum() < 2:
            continue
        e = (out.loc[m, pred] - out.loc[m, ref]).abs()
        cc = np.corrcoef(out.loc[m, pred], out.loc[m, ref])[0, 1]
        out[f'err__{lbl.replace(" ", "_")}'] = out[pred] - out[ref]
        print(f'  {lbl:16s} MAE {e.mean():9.5f}   corr {cc:+.3f}   n={m.sum()}')

    od = Path(a.out_dir)
    od.mkdir(parents=True, exist_ok=True)
    out.to_csv(od / 'real_latents_2theta.csv', index=False)
    np.savez_compressed(od / 'real_recon_2theta.npz', tth=tth,
                        observed=yo.numpy().astype(np.float32),
                        calculated=yp.numpy().astype(np.float32),
                        calculated_fit=yf.numpy().astype(np.float32),
                        rwp=r_noise.astype(np.float32),
                        rwp_esd=r_esd.astype(np.float32),
                        rwp_fit_esd=r_fit.astype(np.float32),
                        sigma=d['sigma'].astype(np.float32))
    print(f'\nwrote {od / "real_latents_2theta.csv"} and {od / "real_recon_2theta.npz"}')


if __name__ == '__main__':
    main()