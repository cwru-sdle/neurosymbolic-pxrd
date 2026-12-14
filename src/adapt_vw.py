#!/usr/bin/env python3
"""
adapt_vw.py -- label-free adaptation on unlabelled real patterns (V -> W).

    source      simulated corpus (pretrained checkpoint)
    adapt on    V real patterns, unlabelled (AM runs)
    test on     W real patterns (wrought runs, held out from adaptation)

No Rietveld label enters any loss; reference values are read only for scoring.

Arms:
    none      pretrained checkpoint without adaptation
    pure      minimise R_wp on unlabelled V patterns
    oracle    adapt directly on W (upper-bound control, not a reported result)

--fix  pin parameters that the reference refinement did not refine:
    none      all predicted latents reach the decoder
    zero      zero shift pinned to 0
    inst      zero shift pinned to 0 (instrument profile is fixed in decoder)
    ref       zero shift 0, b_iso at CIF Uiso 0.01 (0.790 A^2), and crystallite
              size 1 um on the CeO2-calibrated instrument profile
    rietveld  matched conditions of Whitney et al. (2025, Sec. II.D): reference
              instrument profile (instrument_prm_081723), Gaussian size
              broadening (Sizemx = 0), crystallite size 1 um, Uiso 0.01, and
              global calibration zero offset (--zero, default median from
              compare_with_rietveld.py). Free parameters match the refinement:
              phase fractions, lattice constants, microstrain, and SH texture,
              with scale and 7-term Chebyshev background solved in closed form.

--bkg  background handling in both adaptation loss and evaluation:
    fit       scale + 7 Chebyshev terms solved by weighted LSQ (default)
    pred      encoder's predicted background with scale solved

Holdout / seed options:
    --exclude-folders V3-4_insitu    withhold specified V runs from adaptation
    --seed N                         random seed (appends _s<N> when N != 0)
    --arms pure                      skip the oracle control arm

Outputs:
    <out>_<arm>.pt                   adapted encoder state_dict
    <out>_recon.npz                  W reconstructions and tracked snapshots
    <out>_results.csv                summary metrics table
    <out>_predictions_per_frame.csv  full-dataset predictions for pure arm

    python adapt_vw.py <ckpt> --fix rietveld --arms pure
    python adapt_vw.py <ckpt> --fix ref --arms pure --exclude-folders V5-7_insitu
    python adapt_vw.py <ckpt> --fix ref --arms pure --seed 3
"""
from __future__ import annotations

import argparse, copy, math, time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

import paths
REAL_NPZ  = str(paths.REAL_NPZ)           # data/real/
REAL_CSV  = str(paths.REAL_LATENTS)       # results/predict/ (predict_real.py output)
SIM_CACHE = str(paths.CACHE)              # corpus/cache.npz
B_CIF     = 8 * math.pi ** 2 * 0.01      # Uiso 0.01 in all three CIFs
SIZE_REF  = 1.0e4                        # Angstrom: the reference held Size at 1 um

from xrd_model import LitXRDEncoder
from xrd_data import XRDDataModule
from xrd_forward import profile_weights, Batched2ThetaForward
from xrd_decoder_model import INSTRUMENT_081723
from xrd_targets import LATENT_SPEC, PHASES, TTH_GRID
from bkg_fit import (cheb_basis_2theta, fit_scale_bkg, peaks_only, rwp as rwp_of,
                     use_instprm_polarization)

ap = argparse.ArgumentParser()
ap.add_argument('ckpt')
ap.add_argument('--steps', type=int, default=600)
ap.add_argument('--batch', type=int, default=64, help='real frames per step')
ap.add_argument('--lr', type=float, default=1e-5)
ap.add_argument('--ln-only', action='store_true',
                help='adapt only LayerNorm affine params (cautious). Default '
                     'is all parameters, which is what worked.')
ap.add_argument('--fix', choices=('none', 'zero', 'inst', 'ref', 'rietveld'), default='none',
                help='pin decoder inputs the reference did not refine (see docstring)')
ap.add_argument('--bkg', choices=('fit', 'pred'), default='fit',
                help='fit: scale + background in closed form (paper convention); '
                     'pred: network\'s own background (old runs only)')
ap.add_argument('--track', type=int, default=3,
                help='W frames to snapshot during adaptation, for the figure')
ap.add_argument('--snap-at', type=int, nargs='*',
                default=[0, 25, 50, 100, 200, 400, 600])
ap.add_argument('--zero', default='auto',
                help="--fix rietveld: zero shift (deg) that puts the Rietveld values on our "
                     "2-theta axis; 'auto' = median from results/comparison_with_rietveld/simulation_trained_encoder/per_frame.csv")
ap.add_argument('--seed', type=int, default=0)
ap.add_argument('--exclude-folders', nargs='*', default=[],
                help='V sequences left out of the adaptation pool (scored as held out)')
ap.add_argument('--arms', nargs='+', choices=('pure', 'oracle'), default=['pure', 'oracle'],
                help='adaptation arms to run (the unadapted baseline always runs)')
ap.add_argument('--out', default=None,
                help='output prefix; default results/adapt_vw/adapt_vw[_fix..][_s..][_lo..]')
ap.add_argument('--npz', default=REAL_NPZ)
ap.add_argument('--csv', default=REAL_CSV)
ap.add_argument('--cache', default=SIM_CACHE)
a = ap.parse_args()
if a.out is None:
    a.out = 'adapt_vw' if a.fix == 'none' else f'adapt_vw_fix{a.fix}'
    if a.seed:
        a.out += f'_s{a.seed}'
    if a.exclude_folders:
        a.out += '_lo' + '+'.join(a.exclude_folders)
    a.out = str(paths.ADAPT_VW / a.out)
Path(a.out).parent.mkdir(parents=True, exist_ok=True)

torch.manual_seed(a.seed); np.random.seed(a.seed)
dev = 'cuda' if torch.cuda.is_available() else 'cpu'

# data
d  = np.load(a.npz)
df = pd.read_csv(a.csv, low_memory=False)
assert len(df) == d['I'].shape[0], 'row-count mismatch: CSV vs patterns'
I    = torch.tensor(d['I'], dtype=torch.float32)
SIG  = torch.tensor(d['sigma'], dtype=torch.float64)
tth  = d['tth'].astype(np.float64)
assert tth.shape == TTH_GRID.shape and np.abs(tth - TTH_GRID).max() < 1e-9, \
    'real patterns are not on TTH_GRID (re-integrate with integrate_real.py)'

isV  = (df['group'] == 'V').to_numpy()
if a.exclude_folders:
    unknown = set(a.exclude_folders) - set(df.loc[isV, 'folder'])
    assert not unknown, f'not V sequences: {sorted(unknown)}'
    isV &= ~df['folder'].isin(a.exclude_folders).to_numpy()
    print(f'left out of adaptation: {a.exclude_folders} '
          f'({int(df["folder"].isin(a.exclude_folders).sum())} frames)')
idxV, idxW = np.where(isV)[0], np.where((df['group'] == 'W').to_numpy())[0]
print(f'V (adapt, unlabelled) {len(idxV)}    W (held out) {len(idxW)}    '
      f'fix={a.fix}    bkg={a.bkg}    seed={a.seed}    out={a.out}')

dm = XRDDataModule(a.cache, batch_size=128, num_workers=0, noise=True)
dm.setup()
base = LitXRDEncoder.load_from_checkpoint(
    a.ckpt, map_location=dev, tth_grid=dm.tth, scalar_mu=dm.mu, scalar_sd=dm.sd,
    recon_weight=0.5, strict=False).to(dev)
use_instprm_polarization(base)      # checks Polariz. 0.99 (CeO2 instprm), changes nothing

# Background basis on the decoder's 2-theta grid (the grid the patterns live on).
TT = base.forward_model.two_theta.detach().cpu().double()
assert TT.numel() == I.shape[1] and np.abs(TT.numpy() - tth).max() < 1e-9, \
    'decoder grid and real-pattern grid differ'
BASIS = cheb_basis_2theta(TT).to(dev)

# Forward model of the loss AND the scoring. --fix rietveld: the refinement's own.
if a.fix == 'rietveld':
    FM = Batched2ThetaForward(instrument=INSTRUMENT_081723, size_mx=0.0, mustrain_mx=0.0).to(dev)
    if a.zero == 'auto':
        f = paths.COMPARISON_SIM
        if not f.exists():
            raise SystemExit(f'{f} not found: run compare_with_rietveld.py first, or pass --zero <deg>')
        rf = pd.read_csv(f)
        col = next(c for c in ('zero_shift_fitted_rietveld_values_their_instrument', 'zero_gsasinst')
                   if c in rf.columns)
        ZERO = float(rf[col].median())
    else:
        ZERO = float(a.zero)
    print(f'fix=rietveld: their instrument profile, Gaussian size, size 1 um, Uiso 0.01, '
          f'zero shift {ZERO:+.5f} deg (calibration offset to our axis)')
else:
    FM = base.forward_model
    ZERO = 0.0

cond_z = None
if dm.cond_dim:
    raise SystemExit('this corpus conditions on wavelength; not supported here')

# W frames to snapshot: best / median / worst by pre-adaptation rwp
_w = df.iloc[idxW].sort_values('rwp_model_esd')
TRACK = _w.index.to_numpy()[np.linspace(0, len(_w) - 1, a.track).astype(int)]
print(f'tracking W frames {list(TRACK)} for the overlay figure')

KEY = {l.key: i for i, l in enumerate(LATENT_SPEC)}

def batch_of(idx):
    x = I[idx].unsqueeze(1).to(dev)
    c = (torch.full((len(idx), 1), cond_z, dtype=torch.float32, device=dev)
         if cond_z is not None else None)
    return x, c

_warned = set()
_LAST = {}            # latent dict of the last forward(), for the NaN report
def pin(latent):
    """Substitute the reference's fixed values for what it did not refine."""
    if a.fix == 'none':
        return latent
    latent = dict(latent)
    todo = {'zero_shift': ZERO}     # 'inst': the instrument itself is fixed in the decoder
    if a.fix in ('ref', 'rietveld'):
        todo.update({f'{p}__b_iso': B_CIF for p in PHASES})
        todo.update({f'{p}__crystallite_size': SIZE_REF for p in PHASES})
    for k, v in todo.items():
        if k in latent:
            latent[k] = torch.full_like(latent[k], v)
        elif k not in _warned:
            print(f'  !! {k} not in the latent dict -- cannot pin it'); _warned.add(k)
    return latent

def forward(m, idx, weights='noise'):
    """rwp per frame, plus the calculated pattern.

    bkg=fit: scale + background solved in closed form under the SAME weights the
    Rwp uses (noise-model in the loss, ESD in scoring), so the solve minimises
    exactly the quantity being reported."""
    x, c = batch_of(idx)
    p_sc, logits = m(x, c)
    latent = pin(m.to_latent_dict(p_sc, logits))
    _LAST['latent'] = latent
    yo = x.squeeze(1).double()
    if weights == 'esd':
        w = profile_weights(yo, esd=SIG[idx].to(dev).clamp(min=1e-12))
    else:
        w = profile_weights(yo, counts=m.hparams.rwp_counts,
                            sigma_gauss=m.hparams.rwp_sigma_gauss)
    with torch.autocast(device_type=dev, enabled=False):
        if a.bkg == 'fit':
            yp, _ = fit_scale_bkg(peaks_only(FM, latent), yo, w, BASIS)
        else:
            yp = FM(latent, y_obs=yo)['intensity'].double()
    r = rwp_of(yp, yo, w)
    return r, yp, p_sc

@torch.no_grad()
def evaluate(m, idx):
    m.eval()
    rs, yps, ps = [], [], []
    for i in range(0, len(idx), 128):
        r, yp, p = forward(m, idx[i:i + 128], weights='esd')
        rs.append(r.cpu()); yps.append(yp.cpu()); ps.append(p.cpu())
    r = torch.cat(rs); yp = torch.cat(yps)
    p = (torch.cat(ps) * m.sd.cpu() + m.mu.cpu()).numpy()
    for i, l in enumerate(LATENT_SPEC):                 # mirrors predict_real.py
        if   l.transform == 'log': p[:, i] = np.exp(p[:, i])
        elif l.positive:           p[:, i] = np.clip(p[:, i], 1e-6, None)

    out, s = {'rwp_esd': float(r.median())}, df.iloc[idx]
    for pk, lb, wf, nm in (('steel__lat_a', 'a_0', None,        'steel_a'),
                           ('alpha__lat_a', 'a_1', 'WgtFrac_1', 'alpha_a'),
                           ('alpha__lat_c', 'c_1', 'WgtFrac_1', 'alpha_c'),
                           ('beta__lat_a',  'a_2', 'WgtFrac_2', 'beta_a')):
        msk = np.ones(len(s), bool) if wf is None else (s[wf].to_numpy() > 0.02)
        msk &= s[lb].to_numpy() > 0
        out[f'MAE_{nm}'] = float(np.abs(p[msk, KEY[pk]] - s[lb].to_numpy()[msk]).mean())
    for ph in PHASES:                                    # degeneracy watch
        out[f'b_iso_{ph}'] = float(p[:, KEY[f'{ph}__b_iso']].mean())
        out[f'size_{ph}']  = float(np.median(p[:, KEY[f'{ph}__crystallite_size']]))
        for k in [l.key for l in LATENT_SPEC if l.key.startswith(f'{ph}__C(')]:
            out[f'tex_{k}'] = float(p[:, KEY[k]].mean())
    # head outputs for the quantities --fix pins (unread by the decoder when pinned)
    for k in ('zero_shift',):
        if k in KEY:
            out[k] = float(np.median(p[:, KEY[k]]))
    out['bkg'] = a.bkg
    return out, r.numpy(), yp.numpy()

@torch.no_grad()
def predictions_table(m):
    """The encoder's prediction for EVERY frame, in predict_real.py's format (the real-frame
    table + pred__<latent> and pred__frac_<phase> columns), so compare_with_rietveld.py and
    make_figures.py read it directly. No separate prediction run is needed. The heads of the
    parameters --fix pins are written as predicted (the comparison pins them again)."""
    m.eval()
    P, FR = [], []
    for i in range(0, len(df), 256):
        x, c = batch_of(np.arange(i, min(i + 256, len(df))))
        p_sc, logits = m(x, c)
        P.append((p_sc * m.sd + m.mu).cpu()); FR.append(torch.softmax(logits, -1).cpu())
    p, fr = torch.cat(P).numpy(), torch.cat(FR).numpy()
    out = df.copy()
    for i, l in enumerate(LATENT_SPEC):
        v = p[:, i]
        if l.transform == 'log':
            v = np.exp(v)
        elif l.positive:
            v = np.clip(v, 1e-6, None)
        out[f'pred__{l.key}'] = v
    for j, ph in enumerate(PHASES):
        out[f'pred__frac_{ph}'] = fr[:, j]
    for c_ in ('rwp_model', 'rwp_model_esd', 'rwp_fit_esd'):
        if c_ in out:
            out[c_] = np.nan                     # those were the simulation-trained encoder's
    return out


def adapt(arm, snaps):
    m = copy.deepcopy(base).to(dev); m.train()
    if a.ln_only:
        for p_ in m.net.parameters():
            p_.requires_grad_(False)
        train_p = []
        for mod in m.net.modules():
            if isinstance(mod, torch.nn.LayerNorm) or mod.__class__.__name__ == 'LayerNorm1d':
                for p_ in mod.parameters():
                    p_.requires_grad_(True); train_p.append(p_)
    else:
        train_p = [p_ for p_ in m.net.parameters() if p_.requires_grad]
    opt = torch.optim.AdamW(train_p, lr=a.lr, weight_decay=0.0)
    rng = np.random.default_rng(a.seed)
    pool = idxW if arm == 'oracle' else idxV
    t0 = time.time()

    def snapshot(step):
        if arm != 'pure' or step not in a.snap_at:
            return
        m.eval()
        with torch.no_grad():
            r, yp, _ = forward(m, TRACK, weights='esd')
        snaps.append(dict(step=step, rwp=r.cpu().numpy(), ycalc=yp.cpu().numpy()))
        m.train()

    snapshot(0)
    n_bad_frames, n_skipped, run_skipped = 0, 0, 0
    for s in range(a.steps):
        idx = rng.choice(pool, size=min(a.batch, len(pool)), replace=False)
        r, _, _ = forward(m, idx, weights='noise')
        ok = torch.isfinite(r)
        if not ok.all():
            # report the frames and what the encoder predicted for them, then
            # leave them out of this step instead of poisoning every weight
            bad = idx[(~ok).cpu().numpy()]
            n_bad_frames += len(bad)
            if n_bad_frames <= 20:
                lat = _LAST['latent']
                sel = (~ok).nonzero().flatten()
                print(f'    step {s+1}: R_wp not finite for {len(bad)} frame(s): '
                      + ', '.join(f"{df.folder.iloc[j]} GE {int(df.GE_filenumber.iloc[j])}" for j in bad[:5]))
                for k, v in lat.items():
                    if torch.is_tensor(v) and v.dim() >= 1 and v.shape[0] == len(idx):
                        vb = v.detach()[sel]
                        if not torch.isfinite(vb).all() or vb.abs().max() > 1e6:
                            print(f'      {k}: {vb.flatten()[:6].cpu().numpy()}')
            if not ok.any():
                n_skipped += 1; run_skipped += 1
                continue
        loss = r[ok].mean()
        opt.zero_grad(set_to_none=True); loss.backward()
        gnorm = torch.nn.utils.clip_grad_norm_(train_p, 1.0)
        if not torch.isfinite(gnorm):
            n_skipped += 1; run_skipped += 1
            bad_t = [n for n, q in m.net.named_parameters()
                     if q.grad is not None and not torch.isfinite(q.grad).all()]
            print(f'    step {s+1}: non-finite gradient (loss {float(loss.detach()):.4f}) in {len(bad_t)} '
                  f'weight tensors, e.g. {bad_t[:3]} -- step skipped', flush=True)
            opt.zero_grad(set_to_none=True)
            if run_skipped >= 20:
                raise SystemExit('20 consecutive steps with non-finite gradients -- stopping')
            continue
        run_skipped = 0
        opt.step()
        snapshot(s + 1)
        if s < 10 or (s + 1) % 100 == 0:
            print(f'    {arm} {s+1}/{a.steps}  loss {float(loss.detach()):.4f}  grad norm {float(gnorm):.3g}  '
                  f'({time.time()-t0:.0f}s)', flush=True)
    if n_bad_frames or n_skipped:
        print(f'    {arm}: {n_bad_frames} frame evaluations with non-finite R_wp left out, '
              f'{n_skipped} steps skipped')
    torch.save(m.net.state_dict(), f'{a.out}_{arm}.pt')
    return m

# run
res, recon, snaps = {}, {}, []
res['none'], r0, yp0 = evaluate(base, idxW)
recon['none'] = yp0
_, rV0, _ = evaluate(base, idxV)
res['none']['rwp_esd_V'] = float(np.median(rV0))
print(f"baseline  W {res['none']['rwp_esd']:.4f}   V {res['none']['rwp_esd_V']:.4f}")

for arm in a.arms:
    print(f'\n-- {arm} --')
    m = adapt(arm, snaps)
    res[arm], r, yp = evaluate(m, idxW)
    recon[arm] = yp
    _, rV, _ = evaluate(m, idxV)
    res[arm]['rwp_esd_V'] = float(np.median(rV))
    if arm == 'pure':
        f_ = f'{a.out}_predictions_per_frame.csv'
        predictions_table(m).to_csv(f_, index=False)
        print(f'   adapted encoder, every frame -> {f_}')
    print(f"   W {res[arm]['rwp_esd']:.4f}   V {res[arm]['rwp_esd_V']:.4f}   "
          f"MAE steel_a {res[arm]['MAE_steel_a']:.5f}")
    del m
    if dev == 'cuda':
        torch.cuda.empty_cache()

R = pd.DataFrame(res).T
R.to_csv(f'{a.out}_results.csv')

extra = {}
if snaps:
    extra = dict(track_steps=np.array([s['step'] for s in snaps]),
                 track_ycalc=np.stack([s['ycalc'] for s in snaps]),   # (n_snap, n_track, n_q)
                 track_rwp=np.stack([s['rwp'] for s in snaps]))       # (n_snap, n_track)
np.savez_compressed(
    f'{a.out}_recon.npz',
    tth=tth,
    w_index=idxW,
    yobs=I[idxW].numpy(),
    sigma=SIG[idxW].numpy(),
    bkg=np.array(a.bkg),
    **{f'ycalc_{k}': v for k, v in recon.items()},
    track_index=TRACK,
    **extra,
)

ARMS = ('none', *a.arms)
print('\n' + '=' * 72)
print(f'fix = {a.fix}    bkg = {a.bkg} '
      + ('(scale + background fitted in closed form)' if a.bkg == 'fit'
         else '(network\'s own background -- old convention)'))
print(f"{'arm':10s}{'rwp W':>9s}{'rwp V':>9s}{'steel_a':>10s}{'alpha_a':>10s}"
      f"{'alpha_c':>10s}{'beta_a':>10s}")
for k in ARMS:
    v = res[k]
    print(f"{k:10s}{v['rwp_esd']:9.4f}{v['rwp_esd_V']:9.4f}"
          f"{v['MAE_steel_a']:10.5f}{v['MAE_alpha_a']:10.5f}{v['MAE_alpha_c']:10.5f}"
          f"{v['MAE_beta_a']:10.5f}")
print(f"\nGSAS-II on W: {df.iloc[idxW]['rwp_gsas'].median():.4f}")
print('\ndegeneracy watch -- rwp down but these drifting = fit bought with wrong physics')
TEXK = [l.key for l in LATENT_SPEC if '__C(' in l.key]
for k in ARMS:
    v = res[k]
    print(f"  {k:8s} b_iso " + ' '.join(f"{v[f'b_iso_{p}']:.3f}" for p in PHASES)
          + '   size(A) ' + ' '.join(f"{v[f'size_{p}']:.0f}" for p in PHASES)
          + '   zero ' + f"{v.get('zero_shift', float('nan')):+.4f}")
    print(f"  {'':8s} SH " + ' '.join(f"{t.split('__')[0][:2]}{t.split('__')[1]}={v[f'tex_{t}']:+.3f}" for t in TEXK))
if a.fix != 'none':
    print(f'  (pinned: {dict(zero="zero shift", inst="zero shift", ref="zero shift, b_iso, crystallite size", rietveld="zero shift, b_iso, crystallite size; their instrument, Gaussian size")[a.fix]}'
          ' -- those head outputs are not read by the decoder)')
print(f'\nwrote {a.out}_results.csv, {a.out}_recon.npz, {a.out}_predictions_per_frame.csv, '
      + ', '.join(f'{a.out}_{arm}.pt' for arm in a.arms))