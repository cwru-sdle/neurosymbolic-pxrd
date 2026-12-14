"""|dRwp| between the GSAS-II simulated pattern and the differentiable decoder
(evaluated at KG latents) when both fit a noisy observation using identical
closed-form scale + 7-term Chebyshev background and profile weights."""
import sys as _sys, pathlib as _pl
_sys.path.insert(0, str(_pl.Path(__file__).resolve().parent.parent / 'src'))   # run from anywhere
import sys, json, glob
import numpy as np, torch
torch.set_default_dtype(torch.float64)
from xrd_targets import extract_from_kg, vectorise, LATENT_SPEC, N_BKG_COEFFS, TTH_GRID
from xrd_decoder_model import build_ti64_decoder_2theta
from bkg_fit import cheb_basis_2theta, fit_scale_bkg, rwp
import paths
SIM = sys.argv[1] if len(sys.argv) > 1 else str(paths.PATTERNS)
KGD = sys.argv[2] if len(sys.argv) > 2 else str(paths.KG)
N = int(sys.argv[3]) if len(sys.argv) > 3 else 48
dec = build_ti64_decoder_2theta()
basis = cheb_basis_2theta(dec.two_theta_grid)
rng = np.random.default_rng(0)
d_rwp, d_max = [], []
for pdir in sorted(glob.glob(f'{SIM}/pattern_*'))[:N]:
    name = pdir.split('/')[-1]
    arr = np.load(f'{pdir}/pattern.npy'); kg = json.load(open(f'{KGD}/{name}/kg.jsonld'))
    raw = extract_from_kg(kg); v, sx, ok = vectorise(raw)
    lat = {l.key: torch.tensor(x) for l, x in zip(LATENT_SPEC, v) if not l.key.startswith('__bkg')}
    lat['phase_fractions'] = torch.tensor(sx)
    with torch.no_grad():
        out = dec(lat)                                      # peaks only (no bkg_coeffs)
    peaks_dec = out['peaks_only'].numpy()
    g2 = arr[:, 1] - arr[:, 2]                              # GSAS-II peaks only (normalised)
    C, sg = 1e6, 5e-4
    yo = rng.poisson(np.clip(arr[:, 1], 0, None) * C) / C + rng.normal(0, sg, len(g2))
    w = 1.0 / (np.clip(yo, 0, None) / C + sg ** 2)
    T = lambda a: torch.tensor(a)[None]
    r = []
    for pk in (g2, peaks_dec):
        yc, _ = fit_scale_bkg(T(pk), T(yo), T(w), basis)
        r.append(float(rwp(yc, T(yo), T(w))))
    d_rwp.append(abs(r[0] - r[1]))
    d_max.append(np.abs(peaks_dec / peaks_dec.max() - g2 / g2.max()).max())
d_rwp, d_max = np.array(d_rwp), np.array(d_max)
print(f'{len(d_rwp)} patterns: |dRwp| max {d_rwp.max():.1e}, median {np.median(d_rwp):.1e}; '
      f'Rwp ~ {r[0]:.4f}; peak-pattern max|dy|/max: max {d_max.max():.1e}, median {np.median(d_max):.1e}')
