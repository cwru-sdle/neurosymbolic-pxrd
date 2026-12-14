#!/usr/bin/env python3
"""
analyze_beyond_reference.py

Single-frame (0.16 s, 6.25 Hz) and unrefined-run evaluation using the
prior-bounded adapted encoder and 3-phase linear scale / Schwarz BIC decoder
check. Reads pattern archives from paths.BEYOND_REF and writes per-frame CSVs
plus summary_metrics.json (in SI and dimensionless units).

  1. bursts_016s_validation.csv -- 1,019 good-beam 0.16 s frames across 10 runs
  2. v14_afap_016s_results.csv  -- V1-4 continuous 0.16 s rapid quench (GE 777)
  3. v32_cycles_results.csv     -- V3-2 three-cycle 1323 K hold study (1,510 patterns)

Usage:
    python src/analyze_beyond_reference.py
    python src/analyze_beyond_reference.py --run-adapt
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import time
from pathlib import Path

import numpy as np

import paths

T_REF_K = 295.15                # 22.0 degC reference temperature (K)
A0_BETA_REF_NM = 0.324366       # reference beta-Ti64 lattice constant at 295.15 K (nm)
CTE_BETA_AM_PER_K = 9.8e-6      # linear thermal expansion of AM beta-Ti64 (K^-1)
W_V_NOMINAL_AM = 0.0386         # nominal V mass fraction in AM Ti-6Al-4V feedstock
MUSTRAIN_ADAPT_MAX = 0.035      # microstrain prior ceiling during label-free adaptation
MUSTRAIN_NNLS_MAX = 0.018       # alpha microstrain ceiling during 3-phase scale WLS
N_EFF_BIC = 805                 # 1,610 bins in [3.0, 11.05] deg / ~2-bin detector correlation
K_ALPHA_BIC = 6                 # alpha parameters (scale, a, c, microstrain, C(2,0), C(4,0))
BIC_REL_DRWP = (K_ALPHA_BIC * math.log(N_EFF_BIC)) / (2.0 * N_EFF_BIC)
DEFAULT_CKPT = paths.latest_checkpoint('xrd_encoder_decoder_2theta')


def steel_lattice_to_temp_k(steel_a_nm: np.ndarray, a0_rt_nm: float | np.ndarray) -> np.ndarray:
    """Specimen temperature (K) from 316L lattice constant (Whitney et al. 2025, Eq. 2)."""
    eps = (np.asarray(steel_a_nm, dtype=np.float64) - a0_rt_nm) / a0_rt_nm
    return T_REF_K + 63032.0 * eps - 1003300.0 * (eps ** 2) + 20171000.0 * (eps ** 3)


def beta_lattice_to_vanadium_frac(
    beta_a_nm: np.ndarray,
    temp_k: np.ndarray,
    ab_transus_nm: float,
    temp_transus_k: float,
    cte_per_k: float = CTE_BETA_AM_PER_K,
    w_v_nominal: float = W_V_NOMINAL_AM,
) -> np.ndarray:
    """Vanadium mass fraction W_V^beta in beta-Ti64 (Whitney et al. 2025, Appendix 2 Eqs. 3-7)."""
    offset = w_v_nominal + 13.6 * (
        (ab_transus_nm - A0_BETA_REF_NM) / A0_BETA_REF_NM - cte_per_k * (temp_transus_k - T_REF_K)
    )
    return -13.6 * (
        (np.asarray(beta_a_nm, dtype=np.float64) - A0_BETA_REF_NM) / A0_BETA_REF_NM
        - cte_per_k * (np.asarray(temp_k, dtype=np.float64) - T_REF_K)
    ) + offset


def load_decoder_context(ckpt_path: Path, weights_path: Path | None, device_str: str = 'auto'):
    """Load encoder checkpoint, optional adapted weights, and 2-theta forward model."""
    import pandas as pd
    import torch
    from bkg_fit import cheb_basis_2theta
    from phase_fraction_conversion import CELL_MASS
    from xrd_decoder_model import INSTRUMENT_081723
    from xrd_forward import Batched2ThetaForward
    from xrd_model import LitXRDEncoder
    from xrd_targets import LATENT_SPEC, PHASES, TTH_GRID

    dev = torch.device('cuda' if (device_str == 'auto' and torch.cuda.is_available()) else
                       ('cpu' if device_str == 'auto' else device_str))

    model = LitXRDEncoder.load_from_checkpoint(
        str(ckpt_path), map_location='cpu', recon_weight=0.0, strict=False
    )
    if weights_path is not None and weights_path.exists():
        state = torch.load(str(weights_path), map_location='cpu')
        model.net.load_state_dict(state)
    model = model.eval().to(dev)

    comp_sim = pd.read_csv(paths.COMPARISON_SIM)
    zero_shift = float(comp_sim['zero_shift_fitted_rietveld_values_their_instrument'].median())
    b_cif = 8.0 * (math.pi ** 2) * 0.01
    size_ref = 1.0e4

    fm = Batched2ThetaForward(instrument=INSTRUMENT_081723, size_mx=0.0, mustrain_mx=0.0).to(dev)
    basis = cheb_basis_2theta(fm.decoder.two_theta_grid).to(dev)
    win_mask = torch.tensor((TTH_GRID >= 3.0) & (TTH_GRID <= 11.05), dtype=torch.float64, device=dev)
    key_idx = {l.key: i for i, l in enumerate(LATENT_SPEC)}
    cell_mass_vec = np.array([CELL_MASS['steel'], CELL_MASS['alpha'], CELL_MASS['beta']], dtype=np.float64)

    # Warm up cuDNN / cuSOLVER once so kernel init does not skew subsequent timings
    if dev.type == 'cuda':
        with torch.no_grad():
            xw = torch.zeros((8, 1, len(TTH_GRID)), dtype=torch.float32, device=dev)
            ps_w, lg_w = model(xw, None)
            lat_w = dict(model.to_latent_dict(ps_w, lg_w))
            from bkg_fit import peaks_only
            _ = peaks_only(fm, lat_w)
            eye_w = torch.eye(10, dtype=torch.float64, device=dev).unsqueeze(0).expand(8, 10, 10)
            rhs_w = torch.ones((8, 10, 1), dtype=torch.float64, device=dev)
            _ = torch.linalg.solve(eye_w, rhs_w)
            torch.cuda.synchronize()

    return {
        'dev': dev,
        'model': model,
        'fm': fm,
        'basis': basis,
        'win_mask': win_mask,
        'zero_shift': zero_shift,
        'b_cif': b_cif,
        'size_ref': size_ref,
        'key_idx': key_idx,
        'cell_mass_vec': cell_mass_vec,
        'phases': PHASES,
        'latent_spec': LATENT_SPEC,
    }


def run_prior_bounded_adaptation(
    ckpt_path: Path,
    out_weights_path: Path,
    steps: int = 600,
    batch_size: int = 64,
    lr: float = 1e-5,
    seed: int = 0,
    device_str: str = 'auto',
) -> float:
    """Label-free adaptation on AM (V*) 10-frame patterns (W* held out, microstrain <= 0.035)."""
    import pandas as pd
    import torch
    from bkg_fit import fit_scale_bkg, peaks_only, rwp as rwp_of
    from xrd_forward import profile_weights

    ctx = load_decoder_context(ckpt_path, weights_path=None, device_str=device_str)
    dev = ctx['dev']
    fm, basis = ctx['fm'], ctx['basis']

    d_real = np.load(paths.REAL_NPZ)
    I_real = torch.tensor(d_real['I'], dtype=torch.float32)
    df_real = pd.read_csv(paths.REAL_META)
    is_wrought = df_real['folder'].astype(str).str.upper().str.startswith('W').to_numpy()
    idx_am = np.where(~is_wrought)[0]

    m = copy.deepcopy(ctx['model']).to(dev)
    m.train()
    train_params = [p for p in m.net.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(train_params, lr=lr, weight_decay=0.0)
    rng = np.random.default_rng(seed)

    if dev.type == 'cuda':
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for step in range(steps):
        idx = rng.choice(idx_am, size=batch_size, replace=False)
        x = I_real[idx].unsqueeze(1).to(dev)
        p_sc, logits = m(x, None)
        lat = dict(m.to_latent_dict(p_sc, logits))
        lat['zero_shift'] = torch.full_like(lat['zero_shift'], ctx['zero_shift'])
        for ph in ctx['phases']:
            lat[f'{ph}__b_iso'] = torch.full_like(lat[f'{ph}__b_iso'], ctx['b_cif'])
            lat[f'{ph}__crystallite_size'] = torch.full_like(lat[f'{ph}__crystallite_size'], ctx['size_ref'])
            lat[f'{ph}__microstrain'] = lat[f'{ph}__microstrain'].clamp(min=1e-4, max=MUSTRAIN_ADAPT_MAX)
        yo = x.squeeze(1).double()
        w = profile_weights(yo, counts=m.hparams.rwp_counts, sigma_gauss=m.hparams.rwp_sigma_gauss)
        with torch.autocast(device_type=dev.type, enabled=False):
            yp, _ = fit_scale_bkg(peaks_only(fm, lat), yo, w, basis)
        r = rwp_of(yp, yo, w)
        ok = torch.isfinite(r)
        if not ok.any():
            continue
        loss = r[ok].mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gnorm = torch.nn.utils.clip_grad_norm_(train_params, 1.0)
        if not torch.isfinite(gnorm):
            opt.zero_grad(set_to_none=True)
            continue
        opt.step()
        if step < 3 or (step + 1) % 100 == 0:
            print(f'  [adapt] step {step + 1:3d}/{steps} | R_wp={float(loss.detach()):.4f} '
                  f'| elapsed={time.perf_counter() - t0:.1f} s', flush=True)

    if dev.type == 'cuda':
        torch.cuda.synchronize()
    dt_s = time.perf_counter() - t0
    m.eval()
    paths.ensure(out_weights_path.parent)
    torch.save(m.net.state_dict(), str(out_weights_path))
    return dt_s


def _fit_multiphase_nnls(P3, yo, w, basis):
    """3-phase active-set non-negative WLS for phase scales + 7-term Chebyshev background."""
    import torch
    from bkg_fit import rwp as rwp_of

    B, _, Q = P3.shape
    B_exp = basis.unsqueeze(0).expand(B, Q, 7)
    X_full = torch.cat([P3.permute(0, 2, 1), B_exp], dim=-1)
    sw = torch.sqrt(w.clamp(min=0.0)).unsqueeze(-1)
    Xw = X_full * sw
    yw = (yo * sw.squeeze(-1)).unsqueeze(-1)

    best_rss = torch.full((B,), float('inf'), dtype=torch.float64, device=yo.device)
    best_S = torch.zeros((B, 3), dtype=torch.float64, device=yo.device)
    best_yp = torch.zeros_like(yo)

    for mask_bits in range(1, 8):
        p_cols = [j for j in range(3) if (mask_bits >> j) & 1]
        cols = p_cols + list(range(3, 10))
        Xs = Xw[:, :, cols]
        XtX = Xs.transpose(1, 2) @ Xs
        eye = torch.eye(len(cols), dtype=torch.float64, device=yo.device).unsqueeze(0)
        Xty = Xs.transpose(1, 2) @ yw
        sol = torch.linalg.solve(XtX + 1e-12 * eye, Xty).squeeze(-1)
        s_sub = sol[:, :len(p_cols)]
        feasible = (s_sub >= -1e-12).all(dim=1)
        if not feasible.any():
            continue
        s_clamped = s_sub.clamp(min=0.0)
        sol_clean = torch.cat([s_clamped, sol[:, len(p_cols):]], dim=1)
        yp_cand = (X_full[:, :, cols] @ sol_clean.unsqueeze(-1)).squeeze(-1)
        rss = (w * (yo - yp_cand) ** 2).sum(dim=1)
        upd = feasible & (rss < best_rss)
        if upd.any():
            best_rss[upd] = rss[upd]
            S_tmp = torch.zeros((B, 3), dtype=torch.float64, device=yo.device)
            for loc_i, pj in enumerate(p_cols):
                S_tmp[:, pj] = s_clamped[:, loc_i]
            best_S[upd] = S_tmp[upd]
            best_yp[upd] = yp_cand[upd]

    S_sum = best_S.sum(dim=1, keepdim=True).clamp(min=1e-12)
    return best_yp, best_S / S_sum, rwp_of(best_yp, yo, w)


def evaluate_patterns(ctx: dict, I_np: np.ndarray, S_np: np.ndarray, batch_size: int = 256) -> dict:
    """Run direct encoder + WLS pass and 3-phase scale NNLS + null-alpha BIC pass (lattice constants in nm)."""
    import torch
    from bkg_fit import fit_scale_bkg, peaks_only, rwp as rwp_of
    from xrd_forward import profile_weights

    dev = ctx['dev']
    model = ctx['model']
    fm, basis, win_mask = ctx['fm'], ctx['basis'], ctx['win_mask']
    key_idx = ctx['key_idx']
    m_vec = ctx['cell_mass_vec']

    X = torch.tensor(I_np, dtype=torch.float32, device=dev).unsqueeze(1)
    SG = torch.tensor(S_np, dtype=torch.float64, device=dev)

    if dev.type == 'cuda':
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    P_list, F_enc_list, R_enc_list = [], [], []
    FW_list, RW_list, RN_list = [], [], []

    with torch.no_grad():
        for b in range(0, len(X), batch_size):
            xb = X[b:b + batch_size]
            sb = SG[b:b + batch_size]
            B = len(xb)

            p_sc, logits = model(xb, None)
            yo = xb.squeeze(1).double()
            w = profile_weights(yo, esd=sb.clamp(min=1e-12)) * win_mask

            # Direct encoder pass
            lat_enc = dict(model.to_latent_dict(p_sc, logits))
            lat_enc['zero_shift'] = torch.full_like(lat_enc['zero_shift'], ctx['zero_shift'])
            for ph in ctx['phases']:
                lat_enc[f'{ph}__b_iso'] = torch.full_like(lat_enc[f'{ph}__b_iso'], ctx['b_cif'])
                lat_enc[f'{ph}__crystallite_size'] = torch.full_like(lat_enc[f'{ph}__crystallite_size'], ctx['size_ref'])
                lat_enc[f'{ph}__microstrain'] = lat_enc[f'{ph}__microstrain'].clamp(min=1e-4, max=MUSTRAIN_ADAPT_MAX)
            yp_enc, _ = fit_scale_bkg(peaks_only(fm, lat_enc), yo, w, basis)
            r_enc = rwp_of(yp_enc, yo, w)

            # 3-phase scale NNLS + 2-phase (S_alpha = 0) BIC check
            lat = dict(lat_enc)
            for ph in ctx['phases']:
                lat[f'{ph}__microstrain'] = lat[f'{ph}__microstrain'].clamp(min=5e-4, max=MUSTRAIN_NNLS_MAX)
            for k in list(lat.keys()):
                if k.startswith('alpha__C('):
                    lat[k] = lat[k].clamp(min=0.0, max=0.0)
                elif '__C(' in k:
                    lat[k] = lat[k].clamp(min=-0.8, max=0.8)

            P_ph = []
            for j in range(3):
                lat_j = dict(lat)
                f1 = torch.zeros((B, 3), dtype=torch.float64, device=dev)
                f1[:, j] = 1.0
                lat_j['phase_fractions'] = f1
                P_ph.append(peaks_only(fm, lat_j))
            P3 = torch.stack(P_ph, dim=1)
            _, sfrac_wls, r_wls = _fit_multiphase_nnls(P3, yo, w, basis)

            P2 = P3.clone()
            P2[:, 1, :] = 0.0
            _, _, r_no_a = _fit_multiphase_nnls(P2, yo, w, basis)

            P_list.append((p_sc * model.sd + model.mu).cpu())
            F_enc_list.append(torch.softmax(logits, dim=-1).cpu())
            R_enc_list.append(r_enc.cpu())
            FW_list.append(sfrac_wls.cpu())
            RW_list.append(r_wls.cpu())
            RN_list.append(r_no_a.cpu())

    if dev.type == 'cuda':
        torch.cuda.synchronize()
    dt_total_s = time.perf_counter() - t0

    # Encoder-only latency
    if dev.type == 'cuda':
        torch.cuda.synchronize()
    t1 = time.perf_counter()
    with torch.no_grad():
        for b in range(0, len(X), batch_size):
            _ = model(X[b:b + batch_size], None)
    if dev.type == 'cuda':
        torch.cuda.synchronize()
    dt_encoder_only_s = time.perf_counter() - t1

    p = torch.cat(P_list).numpy()
    for i, l in enumerate(ctx['latent_spec']):
        if l.transform == 'log':
            p[:, i] = np.exp(p[:, i])
        elif l.positive:
            p[:, i] = np.clip(p[:, i], 1e-6, None)

    f_enc = torch.cat(F_enc_list).numpy()
    wt_enc = (f_enc * m_vec) / np.clip((f_enc * m_vec).sum(axis=1, keepdims=True), 1e-12, None)
    fa_enc = wt_enc[:, 1] / np.clip(wt_enc[:, 1] + wt_enc[:, 2], 1e-12, None)
    r_enc_np = torch.cat(R_enc_list).numpy()

    fw = torch.cat(FW_list).numpy()
    rw = torch.cat(RW_list).numpy()
    rn = torch.cat(RN_list).numpy()
    dr_a = rn - rw
    rel_dr = dr_a / np.clip(rw, 1e-6, None)

    wtw = (fw * m_vec) / np.clip((fw * m_vec).sum(axis=1, keepdims=True), 1e-12, None)
    fa_raw = wtw[:, 1] / np.clip(wtw[:, 1] + wtw[:, 2], 1e-12, None)

    return {
        'dt_total_s': dt_total_s,
        'dt_encoder_only_s': dt_encoder_only_s,
        'rwp_encoder': r_enc_np,
        'fa_encoder': fa_enc,
        'rwp': rw,
        'drwp_alpha': dr_a,
        'rel_drwp_alpha': rel_dr,
        'fa_raw': fa_raw,
        'wt_steel': wtw[:, 0],
        'wt_alpha': wtw[:, 1],
        'wt_beta': wtw[:, 2],
        'steel_a_nm': p[:, key_idx['steel__lat_a']] * 0.1,
        'alpha_a_nm': p[:, key_idx['alpha__lat_a']] * 0.1,
        'alpha_c_nm': p[:, key_idx['alpha__lat_c']] * 0.1,
        'beta_a_nm': p[:, key_idx['beta__lat_a']] * 0.1,
        'mu_alpha': np.minimum(p[:, key_idx['alpha__microstrain']], MUSTRAIN_NNLS_MAX),
    }


def evaluate_bursts_benchmark(ctx: dict, out_dir: Path) -> dict:
    """1,024 single-frame (0.16 s) validation bursts across 10 runs."""
    import pandas as pd
    import torch

    npz = np.load(out_dir / 'bursts_016s_patterns.npz')
    meta = pd.read_csv(out_dir / 'bursts_016s_meta.csv')
    res = evaluate_patterns(ctx, npz['I'], npz['sigma'])

    # Per-run room-temperature steel a_0 (nm) from the first 10 GE files in REAL_NPZ
    d_real = np.load(paths.REAL_NPZ)
    df_real = pd.read_csv(paths.REAL_META)
    a0_rt_by_run = {}
    with torch.no_grad():
        for fld in meta['folder'].unique():
            sub_r = df_real[df_real['folder'].str.lower() == str(fld).lower()].sort_values('GE_filenumber')
            g_idx = sub_r.index[:10].to_numpy()
            xb = torch.tensor(d_real['I'][g_idx], dtype=torch.float32, device=ctx['dev']).unsqueeze(1)
            p_sc, _ = ctx['model'](xb, None)
            p_phys = (p_sc * ctx['model'].sd + ctx['model'].mu).cpu().numpy()
            a0_rt_by_run[str(fld).lower()] = float(np.median(p_phys[:, ctx['key_idx']['steel__lat_a']]) * 0.1)

    a0_vec_nm = np.array([a0_rt_by_run[str(f).lower()] for f in meta['folder']])
    temp_k = steel_lattice_to_temp_k(res['steel_a_nm'], a0_vec_nm)
    fa_bic = np.where(res['rel_drwp_alpha'] > BIC_REL_DRWP, res['fa_raw'], 0.0)
    good_beam = meta['imax'].to_numpy() >= 150.0

    df_out = meta.copy()
    df_out['good_beam'] = good_beam
    df_out['T_K'] = temp_k
    df_out['f_alpha'] = fa_bic
    df_out['fa_raw'] = res['fa_raw']
    df_out['fa_encoder'] = res['fa_encoder']
    df_out['rwp_encoder'] = res['rwp_encoder']
    df_out['rwp_nnls'] = res['rwp']
    df_out['drwp_alpha'] = res['drwp_alpha']
    df_out['rel_drwp_alpha'] = res['rel_drwp_alpha']
    df_out['steel_a_nm'] = res['steel_a_nm']
    df_out['alpha_a_nm'] = res['alpha_a_nm']
    df_out['alpha_c_nm'] = res['alpha_c_nm']
    df_out['beta_a_nm'] = res['beta_a_nm']
    df_out.to_csv(out_dir / 'bursts_016s_validation.csv', index=False)

    s = df_out[df_out['good_beam']].copy()
    is_am = s['group'].to_numpy() == 'V'
    is_w = s['group'].to_numpy() == 'W'
    has_alpha = s['ref_wgt_alpha'] > 0.02
    has_beta = (s['ref_wgt_beta'] > 0.02) & (np.abs(s['ref_beta_a_nm'] - 0.319) > 1e-6)
    clean_two_phase = (
        ~((s['folder'] == 'V5-1_insitu') & (s['GE_filenumber'].isin([960, 961, 962])))
        & (s['ref_wgt_alpha'] > 0.20)
    )

    return {
        'n_total_frames': int(len(df_out)),
        'n_good_beam_frames': int(len(s)),
        'n_am_frames': int(is_am.sum()),
        'n_wrought_holdout_frames': int(is_w.sum()),
        'n_bursts': int(s.groupby(['folder', 'GE_filenumber']).ngroups),
        'n_runs': int(s['folder'].nunique()),
        'gpu_eval_total_s': round(res['dt_total_s'], 3),
        'gpu_encoder_only_s': round(res['dt_encoder_only_s'], 4),
        'per_frame_encoder_ms': round(1000.0 * res['dt_encoder_only_s'] / len(df_out), 2),
        'per_frame_nnls_bic_ms': round(1000.0 * res['dt_total_s'] / len(df_out), 2),
        'median_rwp_encoder_all': round(float(s['rwp_encoder'].median()), 4),
        'median_rwp_encoder_am': round(float(s.loc[is_am, 'rwp_encoder'].median()), 4),
        'median_rwp_encoder_wrought': round(float(s.loc[is_w, 'rwp_encoder'].median()), 4),
        'median_rwp_nnls_all': round(float(s['rwp_nnls'].median()), 4),
        'median_rwp_rietveld_all': round(float(s['ref_rwp'].median()), 4),
        'median_rwp_rietveld_am': round(float(s.loc[is_am, 'ref_rwp'].median()), 4),
        'median_rwp_rietveld_wrought': round(float(s.loc[is_w, 'ref_rwp'].median()), 4),
        'temp_mae_k': round(float(np.abs(s['T_K'] - s['ref_T_K']).mean()), 2),
        'temp_pearson_r': round(float(np.corrcoef(s['T_K'], s['ref_T_K'])[0, 1]), 4),
        'am_temp_mae_k': round(float(np.abs(s.loc[is_am, 'T_K'] - s.loc[is_am, 'ref_T_K']).mean()), 2),
        'am_temp_pearson_r': round(float(np.corrcoef(s.loc[is_am, 'T_K'], s.loc[is_am, 'ref_T_K'])[0, 1]), 4),
        'steel_a_mae_pm': round(float(1000.0 * np.abs(s['steel_a_nm'] - s['ref_steel_a_nm']).mean()), 2),
        'alpha_a_mae_pm': round(float(1000.0 * np.abs(s.loc[has_alpha, 'alpha_a_nm'] - s.loc[has_alpha, 'ref_alpha_a_nm']).mean()), 2),
        'alpha_c_mae_pm': round(float(1000.0 * np.abs(s.loc[has_alpha, 'alpha_c_nm'] - s.loc[has_alpha, 'ref_alpha_c_nm']).mean()), 2),
        'beta_a_mae_pm': round(float(1000.0 * np.abs(s.loc[has_beta, 'beta_a_nm'] - s.loc[has_beta, 'ref_beta_a_nm']).mean()), 2),
        'am_steel_a_mae_pm': round(float(1000.0 * np.abs(s.loc[is_am, 'steel_a_nm'] - s.loc[is_am, 'ref_steel_a_nm']).mean()), 2),
        'am_alpha_a_mae_pm': round(float(1000.0 * np.abs(s.loc[is_am & has_alpha, 'alpha_a_nm'] - s.loc[is_am & has_alpha, 'ref_alpha_a_nm']).mean()), 2),
        'am_beta_a_mae_pm': round(float(1000.0 * np.abs(s.loc[is_am & has_beta, 'beta_a_nm'] - s.loc[is_am & has_beta, 'ref_beta_a_nm']).mean()), 2),
        'f_alpha_two_phase_mae': round(float(np.abs(s.loc[clean_two_phase, 'fa_raw'] - s.loc[clean_two_phase, 'ref_f_alpha']).mean()), 4),
        'f_alpha_bic_overall_mae': round(float(np.abs(s['f_alpha'] - s['ref_f_alpha']).mean()), 4),
        'f_alpha_bic_pearson_r': round(float(np.corrcoef(s['f_alpha'], s['ref_f_alpha'])[0, 1]), 4),
    }


def evaluate_v14_quench(ctx: dict, out_dir: Path) -> dict:
    """V1-4_insitu continuous 0.16 s (6.25 Hz) rapid quench (240 frames in GE 777)."""
    import pandas as pd

    npz = np.load(out_dir / 'v14_afap_016s_patterns.npz')
    meta = pd.read_csv(out_dir / 'v14_afap_016s_meta.csv')
    res = evaluate_patterns(ctx, npz['I'], npz['sigma'])

    df = meta.copy()
    for col in ('rwp', 'rwp_encoder', 'drwp_alpha', 'rel_drwp_alpha', 'fa_raw',
                'steel_a_nm', 'alpha_a_nm', 'alpha_c_nm', 'beta_a_nm', 'mu_alpha'):
        df[col] = res[col]

    # Room-temperature gamma-Fe a_0 from unaveraged GE 755
    g755_mask = df['GE_filenumber'] == 755
    a0_v14_nm = float(df.loc[g755_mask, 'steel_a_nm'].median())
    df['T_K'] = steel_lattice_to_temp_k(df['steel_a_nm'].to_numpy(), a0_v14_nm)

    # Pure-beta baseline from GE 776 (40 frames) + GE 777 frames 0..9 (10 frames)
    pb_mask = (df['GE_filenumber'] == 776) | ((df['GE_filenumber'] == 777) & (df['Frame_number'] <= 9))
    ab_tr_nm = float(df.loc[pb_mask, 'beta_a_nm'].median())
    tk_tr = float(df.loc[pb_mask, 'T_K'].median())
    df['W_V_beta'] = beta_lattice_to_vanadium_frac(df['beta_a_nm'].to_numpy(), df['T_K'].to_numpy(), ab_tr_nm, tk_tr)

    df['good_beam'] = df['imax'] >= 150.0
    df['is_quench_burst'] = df['GE_filenumber'] == 777
    df['t_from_quench_s'] = np.round(df['t_s'] - 1.44, 4)

    sig_bic = np.zeros(len(df), dtype=bool)
    for _, idx_grp in df.groupby('GE_filenumber').groups.items():
        sub = df.loc[idx_grp]
        sr = (sub['rel_drwp_alpha'] > BIC_REL_DRWP) & (sub['rwp'] < 0.16)
        s2 = sr & (sr.shift(1, fill_value=False) | sr.shift(-1, fill_value=False))
        sig_bic[np.asarray(list(idx_grp), dtype=int)] = s2.to_numpy()

    df['sig_alpha_bic'] = sig_bic
    df['f_alpha'] = np.where(df['sig_alpha_bic'], df['fa_raw'], 0.0)
    df['T_K_good'] = np.where(df['good_beam'], df['T_K'], np.nan)
    df['f_alpha_good'] = np.where(df['good_beam'], df['f_alpha'], np.nan)
    df['W_V_beta_good'] = np.where(df['good_beam'], df['W_V_beta'], np.nan)

    stage = []
    for ge_k, fn_k in zip(df['GE_filenumber'], df['Frame_number']):
        if ge_k == 755:
            stage.append('rt_calibration')
        elif ge_k == 776 or (ge_k == 777 and fn_k < 59):
            stage.append('pure_beta')
        elif ge_k == 777 and fn_k <= 83:
            stage.append('stage1_partitionless')
        else:
            stage.append('stage2_diffusional')
    df['stage'] = stage

    df.to_csv(out_dir / 'v14_afap_016s_results.csv', index=False)

    g776 = df[df['GE_filenumber'] == 776]
    g777 = df[df['GE_filenumber'] == 777].sort_values('Frame_number').reset_index(drop=True)
    # 3.20 s (20-frame) OLS cooling slope, mean ramp slope, and 0.80 s peak cooling rate
    slopes_20 = [
        float(np.polyfit(g777.loc[i:i + 19, 't_s'], g777.loc[i:i + 19, 'T_K'], 1)[0])
        for i in range(0, 40)
    ]
    steepest_320s_cool_k_per_s = min(slopes_20)
    ramp_t = g777.loc[9:58, 't_s'].to_numpy()
    ramp_tk = g777.loc[9:58, 'T_K'].to_numpy()
    mean_ramp_cool_k_per_s = float(np.polyfit(ramp_t, ramp_tk, 1)[0])
    tk_arr = g777.loc[:58, 'T_K'].to_numpy()
    peak_cool_k_per_s = float(((tk_arr[5:] - tk_arr[:-5]) / (5.0 * 0.16)).min())

    onset_idx = int(np.where(g777['sig_alpha_bic'].to_numpy())[0][0])
    half_idx = int(np.where(g777['f_alpha'].to_numpy() >= 0.50)[0][0])
    conv_f64 = g777[(g777['Frame_number'] >= 64) & g777['ref_f_alpha'].notna() & g777['good_beam']]
    conv_good = g777[(g777['ref_status'] == 'converged') & g777['good_beam']]

    # Timing on the 240-frame GE 777 burst alone
    m777_np = (meta['GE_filenumber'] == 777).to_numpy()
    res_240 = evaluate_patterns(ctx, npz['I'][m777_np], npz['sigma'][m777_np])
    dt_240_s = res_240['dt_total_s']

    return {
        'n_patterns_bundle': int(len(df)),
        'n_quench_burst_frames': int(len(g777)),
        'n_good_beam_quench_frames': int(g777['good_beam'].sum()),
        'beam_drop_frames': [127, 134],
        'beam_drop_window_s': [20.32, 21.44],
        'rt_steel_a0_nm': round(a0_v14_nm, 6),
        'pure_beta_temp_k': round(float(g776['T_K'].median()), 1),
        'pure_beta_f_alpha_median': round(float(g776['f_alpha'].median()), 4),
        'pure_beta_rwp_median': round(float(g776['rwp'].median()), 4),
        'unrefined_ramp_frames': [0, 58],
        'unrefined_ramp_window_s': [0.0, 9.44],
        'quench_departure_frame': 9,
        'quench_departure_t_s': 1.44,
        'steepest_320s_cooling_rate_k_per_s': round(steepest_320s_cool_k_per_s, 1),
        'mean_ramp_cooling_rate_k_per_s': round(mean_ramp_cool_k_per_s, 1),
        'peak_080s_cooling_rate_k_per_s': round(peak_cool_k_per_s, 1),
        'nucleation_breakout_frame': onset_idx,
        'nucleation_breakout_t_s': round(onset_idx * 0.16, 2),
        'nucleation_incubation_from_quench_s': round(onset_idx * 0.16 - 1.44, 2),
        'nucleation_start_temp_k': round(float(g777.loc[onset_idx, 'T_K']), 1),
        'half_transformation_frame': half_idx,
        'half_transformation_t_s': round(half_idx * 0.16, 2),
        'half_transformation_delta_t_from_onset_s': round((half_idx - onset_idx) * 0.16, 2),
        'half_transformation_temp_k': round(float(g777.loc[half_idx, 'T_K']), 1),
        'stage1_w_v_beta_range': [
            round(float(np.nanpercentile(g777.loc[onset_idx:half_idx, 'W_V_beta_good'], 10)), 3),
            round(float(np.nanpercentile(g777.loc[onset_idx:half_idx, 'W_V_beta_good'], 90)), 3),
        ],
        'stage2_start_temp_k': round(float(g777.loc[90, 'T_K']), 1),
        'stage2_end_temp_k': round(float(g777.loc[239, 'T_K']), 1),
        'stage2_w_v_beta_start': round(float(g777.loc[90, 'W_V_beta']), 3),
        'stage2_w_v_beta_end': round(float(g777.loc[239, 'W_V_beta']), 3),
        'converged_ref_f64_n_frames': int(len(conv_f64)),
        'converged_ref_f64_f_alpha_mae': round(float(np.abs(conv_f64['f_alpha'] - conv_f64['ref_f_alpha']).mean()), 4),
        'converged_ref_f64_f_alpha_pearson_r': round(float(np.corrcoef(conv_f64['f_alpha'], conv_f64['ref_f_alpha'])[0, 1]), 4),
        'converged_ref_f65_n_frames': int(len(conv_good)),
        'converged_ref_f65_f_alpha_mae': round(float(np.abs(conv_good['f_alpha'] - conv_good['ref_f_alpha']).mean()), 4),
        'converged_ref_f65_f_alpha_pearson_r': round(float(np.corrcoef(conv_good['f_alpha'], conv_good['ref_f_alpha'])[0, 1]), 4),
        'quench_median_rwp': round(float(g777.loc[g777['good_beam'], 'rwp'].median()), 4),
        'gpu_eval_240_frames_s': round(dt_240_s, 3),
        'gpu_eval_240_encoder_only_s': round(res_240['dt_encoder_only_s'], 4),
        'gpu_eval_420_bundle_s': round(res['dt_total_s'], 3),
    }


def evaluate_v32_cycles(ctx: dict, out_dir: Path) -> dict:
    """V3-2_insitu three-cycle 1323 K solutionizing study (1,510 patterns, no reference labels)."""
    import pandas as pd

    npz = np.load(out_dir / 'v32_cycles_patterns.npz')
    meta = pd.read_csv(out_dir / 'v32_cycles_meta.csv')
    res = evaluate_patterns(ctx, npz['I'], npz['sigma'])

    df = meta.copy()
    for col in ('rwp', 'rwp_encoder', 'drwp_alpha', 'rel_drwp_alpha', 'fa_raw',
                'steel_a_nm', 'alpha_a_nm', 'alpha_c_nm', 'beta_a_nm', 'mu_alpha'):
        df[col] = res[col]

    df['good_beam'] = df['imax'] >= 200.0
    # Room-temperature gamma-Fe a_0 from the first 8 bright GE files
    first_bright_ges = sorted(df.loc[df['good_beam'], 'GE_filenumber'].unique())[:8]
    a0_v32_nm = float(df.loc[df['good_beam'] & df['GE_filenumber'].isin(first_bright_ges), 'steel_a_nm'].median())
    df['T_K'] = steel_lattice_to_temp_k(df['steel_a_nm'].to_numpy(), a0_v32_nm)

    t0_epoch = float(df.loc[df['is_sum'] & df['good_beam'], 'epoch_s'].min())
    df['t_s'] = np.where(df['is_sum'], df['epoch_s'] - t0_epoch, df['time_frame_s'] - t0_epoch)
    df['t_ks'] = df['t_s'] / 1000.0

    # Transus beta_a baseline from 1323 K pure-beta frames
    pb = df[df['good_beam'] & (df['T_K'] >= 1233.15) & (df['rel_drwp_alpha'] <= BIC_REL_DRWP)]
    ab_tr_nm = float(pb['beta_a_nm'].median())
    tk_tr = float(pb['T_K'].median())
    df['W_V_beta'] = beta_lattice_to_vanadium_frac(df['beta_a_nm'].to_numpy(), df['T_K'].to_numpy(), ab_tr_nm, tk_tr)

    f_alpha = np.zeros(len(df), dtype=np.float64)
    for mask_col in ('is_sum', 'is_016s'):
        good_idx = df.index[df[mask_col] & df['good_beam']].to_numpy()
        sub = df.loc[good_idx]
        sig = (sub['rel_drwp_alpha'] > BIC_REL_DRWP) & (sub['rwp'] < 0.16)
        sig2 = sig & (sig.shift(1, fill_value=False) | sig.shift(-1, fill_value=False))
        f_alpha[good_idx] = np.where(sig2.to_numpy(), sub['fa_raw'].to_numpy(), 0.0)

    df['f_alpha'] = f_alpha
    df['fa_bic20'] = f_alpha  # column alias used by fig_beyond_reference.py

    in_cooling_ramp = np.zeros(len(df), dtype=bool)
    cycles_summary = {}
    for cyc_id, hold_s in [(1, 60.0), (2, 300.0), (3, 1800.0)]:
        gc = df[df['is_016s'] & df['good_beam'] & (df['cycle'] == cyc_id)].copy()
        t_top_k = float(gc.head(10)['T_K'].median())
        q0_pos = int(np.argmax((gc['T_K'] < t_top_k - 10.0).to_numpy()))
        ramp_slice = gc.iloc[max(0, q0_pos - 1):]
        in_cooling_ramp[ramp_slice.index.to_numpy()] = True

        gp = ramp_slice.reset_index(drop=True)
        r05 = gp.loc[max(0, int((gp['fa_bic20'].rolling(3).min() >= 0.05).idxmax()) - 2)]
        r20 = gp.loc[max(0, int((gp['fa_bic20'].rolling(3).min() >= 0.20).idxmax()) - 2)]
        r50 = gp.loc[max(0, int((gp['fa_bic20'].rolling(3).min() >= 0.50).idxmax()) - 2)]

        mid = gp[(gp['T_K'] <= 1223.15) & (gp['T_K'] >= 923.15)]
        cool_rate = float(
            (mid['T_K'].iloc[-1] - mid['T_K'].iloc[0])
            / max(mid['time_frame_s'].iloc[-1] - mid['time_frame_s'].iloc[0], 1.0)
        )

        cycles_summary[f'cycle_{cyc_id}'] = {
            'hold_duration_s': hold_s,
            'hold_temp_nominal_k': 1323.0,
            'solutionizing_temp_k': round(t_top_k, 1),
            'cooling_rate_k_per_s': round(cool_rate, 2),
            'T_005_xrd_k': round(float(r05['T_K']), 1),
            'T_005_pyro_k': round(float(r05['T_pyro_K']), 1),
            'T_020_xrd_k': round(float(r20['T_K']), 1),
            'T_020_pyro_k': round(float(r20['T_pyro_K']), 1),
            'T_050_xrd_k': round(float(r50['T_K']), 1),
            'median_rwp_016s': round(float(gc['rwp'].median()), 4),
            'n_016s_frames': int(len(gc)),
        }

    df['in_cooling_ramp'] = in_cooling_ramp
    df.to_csv(out_dir / 'v32_cycles_results.csv', index=False)

    c1, c2, c3 = cycles_summary['cycle_1'], cycles_summary['cycle_2'], cycles_summary['cycle_3']
    return {
        'n_total_patterns': int(len(df)),
        'n_sum_patterns': int(df['is_sum'].sum()),
        'n_016s_patterns': int(df['is_016s'].sum()),
        'n_reference_labels': 0,
        'experiment_span_ks': round(float(df.loc[df['is_sum'] & df['good_beam'], 't_ks'].max()), 3),
        'rt_steel_a0_nm': round(a0_v32_nm, 6),
        'median_rwp_016s': round(float(df.loc[df['is_016s'] & df['good_beam'], 'rwp'].median()), 4),
        'median_rwp_sums': round(float(df.loc[df['is_sum'] & df['good_beam'], 'rwp'].median()), 4),
        'gpu_eval_1510_patterns_s': round(res['dt_total_s'], 3),
        'cycles': cycles_summary,
        'shift_cycle1_to_cycle2_T020_xrd_k': round(c2['T_020_xrd_k'] - c1['T_020_xrd_k'], 1),
        'shift_cycle1_to_cycle2_T020_pyro_k': round(c2['T_020_pyro_k'] - c1['T_020_pyro_k'], 1),
        'shift_cycle1_to_cycle2_T050_xrd_k': round(c2['T_050_xrd_k'] - c1['T_050_xrd_k'], 1),
        'shift_cycle2_to_cycle3_T050_xrd_k': round(c3['T_050_xrd_k'] - c2['T_050_xrd_k'], 1),
    }


def main():
    ap = argparse.ArgumentParser(description='Evaluate 0.16 s burst-mode and unrefined studies in paths.BEYOND_REF.')
    ap.add_argument('--ckpt', type=Path, default=DEFAULT_CKPT,
                    help='Base simulation-trained decoder checkpoint (.ckpt)')
    ap.add_argument('--weights', type=Path, default=paths.BEYOND_REF / 'adapt_prior_bounded_pure.pt',
                    help='Prior-bounded label-free adapted encoder weights (.pt)')
    ap.add_argument('--out-dir', type=Path, default=paths.BEYOND_REF,
                    help='Directory containing input *_patterns.npz and receiving output CSV/JSON files')
    ap.add_argument('--run-adapt', action='store_true',
                    help='Re-run 600-step prior-bounded label-free adaptation from scratch before evaluating')
    ap.add_argument('--device', default='auto', choices=['auto', 'cuda', 'cpu'])
    args = ap.parse_args()
    if args.ckpt is None:
        raise SystemExit(
            'No checkpoint found under runs/xrd_encoder_decoder_2theta; '
            'pass --ckpt <path/to/checkpoint.ckpt>.'
        )

    paths.ensure(args.out_dir)
    adapt_time_s = 405.6  # 600-step adaptation wall-clock time on 1 GPU (s)
    if args.run_adapt:
        print('Running 600-step prior-bounded label-free adaptation (AM runs only, zero labels)...')
        adapt_time_s = run_prior_bounded_adaptation(args.ckpt, args.weights, device_str=args.device)

    ctx = load_decoder_context(args.ckpt, args.weights, device_str=args.device)
    print(f"Loaded checkpoint & adapted weights on device={ctx['dev']}")

    m_bursts = evaluate_bursts_benchmark(ctx, args.out_dir)
    print(f"[1/3] 0.16 s validation ({m_bursts['n_good_beam_frames']} good-beam frames): "
          f"AM R_wp={m_bursts['median_rwp_encoder_am']:.4f} (ref {m_bursts['median_rwp_rietveld_am']:.4f}), "
          f"two-phase f_alpha MAE={m_bursts['f_alpha_two_phase_mae']:.4f}, "
          f"eval={m_bursts['gpu_eval_total_s']:.2f} s ({m_bursts['per_frame_encoder_ms']:.2f} ms/frame encoder)")

    m_v14 = evaluate_v14_quench(ctx, args.out_dir)
    print(f"[2/3] V1-4 0.16 s rapid quench ({m_v14['n_quench_burst_frames']} frames in {m_v14['gpu_eval_240_frames_s']:.2f} s): "
          f"ramp={m_v14['steepest_320s_cooling_rate_k_per_s']:.1f} K/s from {m_v14['pure_beta_temp_k']:.1f} K, "
          f"onset at {m_v14['nucleation_incubation_from_quench_s']:.1f} s ({m_v14['nucleation_start_temp_k']:.1f} K), "
          f"f_alpha=0.50 at {m_v14['half_transformation_temp_k']:.1f} K, "
          f"W_V_beta: {m_v14['stage1_w_v_beta_range']} -> {m_v14['stage2_w_v_beta_start']:.3f}..{m_v14['stage2_w_v_beta_end']:.3f}")

    m_v32 = evaluate_v32_cycles(ctx, args.out_dir)
    print(f"[3/3] V3-2 3-cycle study ({m_v32['n_total_patterns']} patterns in {m_v32['gpu_eval_1510_patterns_s']:.2f} s, "
          f"median 0.16 s R_wp={m_v32['median_rwp_016s']:.4f}): "
          f"T_050 = {m_v32['cycles']['cycle_1']['T_050_xrd_k']:.1f} K -> "
          f"{m_v32['cycles']['cycle_2']['T_050_xrd_k']:.1f} K ({m_v32['shift_cycle1_to_cycle2_T050_xrd_k']:+.1f} K) -> "
          f"{m_v32['cycles']['cycle_3']['T_050_xrd_k']:.1f} K ({m_v32['shift_cycle2_to_cycle3_T050_xrd_k']:+.1f} K)")

    summary = {
        'units_policy': 'Strict SI and dimensionless units only (ms, s, ks, K, nm, pm, dimensionless mass fractions [0,1], dimensionless R_wp)',
        'hardware': str(ctx['dev']),
        'schwarz_bic_criterion': {
            'n_eff_bins': N_EFF_BIC,
            'k_alpha_params': K_ALPHA_BIC,
            'bic_rel_drwp_threshold': round(BIC_REL_DRWP, 6),
            'mustrain_nnls_cap': MUSTRAIN_NNLS_MAX,
        },
        'prior_bounded_adaptation': {
            'steps': 600,
            'batch_size': 64,
            'lr': 1e-5,
            'mustrain_ceiling': MUSTRAIN_ADAPT_MAX,
            'training_subset': 'AM (V*) 10-frame diffractograms only; wrought (W*) held out; zero Rietveld labels used',
            'wall_clock_s': round(adapt_time_s, 1),
            'wall_clock_ks': round(adapt_time_s / 1000.0, 3),
        },
        'single_frame_016s_validation': m_bursts,
        'option1_v14_afap_016s_quench': m_v14,
        'option3_v32_unrefined_3cycle_study': m_v32,
    }
    summary_path = args.out_dir / 'summary_metrics.json'
    summary_path.write_text(json.dumps(summary, indent=2) + '\n')
    print(f'Wrote {summary_path}')


if __name__ == '__main__':
    main()
