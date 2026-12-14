"""Decoder (latents parsed from kg.jsonld) vs the GSAS-II pattern.npy."""
import sys as _sys, pathlib as _pl
_sys.path.insert(0, str(_pl.Path(__file__).resolve().parent.parent / 'src'))   # run from anywhere
import sys, json, glob
import numpy as np
import torch
torch.set_default_dtype(torch.float64)
from xrd_targets import (extract_from_kg, vectorise, LATENT_SPEC, N_BKG_COEFFS, TTH_GRID,
                         CONSTANT_LATENTS)
from xrd_decoder_model import build_ti64_decoder_2theta

import paths
sim = sys.argv[1] if len(sys.argv) > 1 else str(paths.PATTERNS)
kgd = sys.argv[2] if len(sys.argv) > 2 else str(paths.KG)
dec = build_ti64_decoder_2theta()
assert np.abs(dec.two_theta_grid.numpy() - TTH_GRID).max() == 0
worst = 0.0
for pdir in sorted(glob.glob(f'{sim}/pattern_*'))[:int(sys.argv[3]) if len(sys.argv) > 3 else 48]:
    name = pdir.split('/')[-1]
    arr = np.load(f'{pdir}/pattern.npy')
    kg = json.load(open(f'{kgd}/{name}/kg.jsonld'))
    raw = extract_from_kg(kg)
    v, sx, ok = vectorise(raw)
    assert ok, [l.kg_name for l, x in zip(LATENT_SPEC, v) if not np.isfinite(x)]
    lat = {}
    for l, x in zip(LATENT_SPEC, v):
        if not l.key.startswith('__bkg'):
            lat[l.key] = torch.tensor(x)
    lat['phase_fractions'] = torch.tensor(sx)
    dc = raw['bkg_dc']
    lat['bkg_coeffs'] = torch.tensor([dc] + [raw[f'bkg_c{i}_frac'] * dc for i in range(1, N_BKG_COEFFS)])
    for k, c in CONSTANT_LATENTS.items():
        lat[k] = torch.tensor(c)
    with torch.no_grad():
        out = dec(lat)
    y = out['intensity'].numpy()
    m = y.max()
    dy = np.abs(y / m - arr[:, 1]).max()
    db = np.abs(out['background'].numpy() / m - arr[:, 2]).max()
    dx = np.abs(arr[:, 0] - TTH_GRID).max()
    # how many reflections GSAS-II listed vs the decoder's list
    n_g2 = {}
    for r in kg['xrdsim:hasReflection']:
        ph = r['@id'].split('_')[-2]
        n_g2[ph] = n_g2.get(ph, 0) + 1
    n_dec = {p: int(out['aux'][p]['in_list'].sum()) for p in ('steel', 'alpha', 'beta')}
    worst = max(worst, dy)
    print(f'{name}: max|dy|/max = {dy:.2e}  bkg {db:.2e}  grid {dx:.1e}  refl g2 {n_g2} dec {n_dec}')
print(f'worst {worst:.2e}')
