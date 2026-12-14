#!/usr/bin/env python3
"""
xrd_targets.py

The encoder's output is the decoder's latent dict (SymbolicXRDDecoder2Theta,
built by build_ti64_decoder_2theta in xrd_decoder_model.py). There is no
adapter between the two.

Units are converted once, here, when kg.jsonld is parsed. The KG stores
GSAS-II conventions (microns, microstrain x1e-6, U_iso, 2-theta zero shift,
GSAS-II SH coefficients); the decoder takes Angstrom, fractional strain,
B_iso, 2-theta degrees and the same SH coefficients.

Everything is on ONE 2-theta grid, TTH_GRID: the 2000 pyFAI bin centres over
3-13 deg (azimint.json), which is where the real patterns are integrated,
where GSAS-II simulates, and where the decoder computes. No q, no resampling.

Latent keys:

    {phase}__lat_a              Angstrom
    {phase}__lat_c              Angstrom      (alpha only; hex)
    {phase}__crystallite_size   Angstrom      <- KG micron  x 1e4   (Lorentzian, LGmix 1)
    {phase}__microstrain        fractional    <- KG x1e-6   x 1e-6  (Gaussian, LGmix 0)
    {phase}__b_iso              Angstrom^2    <- KG U_iso    x 8*pi^2
    {phase}__C(L,N)             GSAS-II cylindrical SH texture coefficients
                                steel C(4,1) C(6,1) C(8,1); alpha C(2,0) C(4,0); beta C(4,1)
    phase_fractions             (3,) sums to 1
    zero_shift                  2-theta degrees (native)
    bkg_coeffs                  (7,) chebyschev-1 over TTH_GRID, assembled in the model
    scale_factor                pinned to 1.0, see below

NOT latents (constant in the corpus, defaults of the decoder):
    instrument U V W X Y, SH/L, polarization, wavelength (CeO2 calibration,
    instrument_ceo2_pyfai.instprm), sample displacement (per-run calibration:
    along the beam it is a uniform 2-theta scale, degenerate with the cells),
    March-Dollase r (replaced by the SH coefficients).

SCALE FACTOR is not predicted. ycalc = scale * [peaks + bkg_frac*5000*cheb]
and pattern.npy stores ycalc/ycalc.max(), so scale cancels exactly. It is
pinned to 1.0 and the reconstruction loss solves the true scale in closed
form (bkg_fit.fit_scale_bkg).
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

PHASES = ('steel', 'alpha', 'beta')
N_BKG_COEFFS = 7          # simulate.py: chebyschev-1, 7 terms
BKG_DC_CONST = 5000.0     # simulate.py: bkg_dc = bkg_frac * scale * 5000

# The one 2-theta grid (degrees): pyFAI bin centres, radial_range (3, 13), npt 2000.
TTH_MIN, TTH_MAX, N_TTH = 3.0025, 12.9975, 2000
TTH_GRID = 3.0 + 0.005 * (np.arange(N_TTH) + 0.5)

SIZE_IS_SAMPLED = True           # Lorentzian crystallite size per phase
FIT_CAGLIOTI_UVY = False         # instrument profile fixed at CeO2 calibration

# Cylindrical SH terms per phase (GSASIIlattice.GenSHCoeffT(laue, '0', order, False))
SH_ORDERS = {'steel': 8, 'alpha': 4, 'beta': 4}
SH_TERMS = {'steel': [(4, 1), (6, 1), (8, 1)], 'alpha': [(2, 0), (4, 0)], 'beta': [(4, 1)]}


@dataclass(frozen=True)
class Latent:
    """One scalar entry of the decoder's latent dict."""
    key: str              # EXACT decoder latent key
    kg_name: str          # name produced by extract_from_kg
    transform: str = 'identity'    # 'identity' | 'log'
    positive: bool = False         # decoder requires > 0 -> exp (log) or clamp(min=1e-6)

    def forward(self, v):
        return np.log(np.clip(v, 1e-12, None)) if self.transform == 'log' else v

    def inverse(self, v):
        return np.exp(v) if self.transform == 'log' else v


def _build_spec() -> list[Latent]:
    s: list[Latent] = []
    for p in PHASES:
        s.append(Latent(f'{p}__lat_a', f'lat_a_{p}', positive=True))
        if p == 'alpha':
            s.append(Latent(f'{p}__lat_c', f'lat_c_{p}', positive=True))
        if SIZE_IS_SAMPLED:
            s.append(Latent(f'{p}__crystallite_size', f'size_{p}', 'log', positive=True))
        s.append(Latent(f'{p}__microstrain', f'strain_{p}', 'log', positive=True))
        s.append(Latent(f'{p}__b_iso', f'b_iso_{p}', positive=True))
        for L, N in SH_TERMS[p]:
            s.append(Latent(f'{p}__C({L},{N})', f'sh_{p}_C({L},{N})'))
    s.append(Latent('zero_shift', 'zero_shift'))
    # Background in a scale-free, well-conditioned parameterisation:
    # log of the DC term plus 6 unconstrained ratios. The model assembles
    # these into the decoder's (7,) bkg_coeffs tensor.
    s.append(Latent('__bkg_dc', 'bkg_dc', 'log', positive=True))
    for ci in range(1, N_BKG_COEFFS):
        s.append(Latent(f'__bkg_c{ci}', f'bkg_c{ci}_frac'))
    return s


LATENT_SPEC: list[Latent] = _build_spec()
LATENT_KEYS = [l.key for l in LATENT_SPEC]
KG_NAMES = [l.kg_name for l in LATENT_SPEC]
N_LATENT = len(LATENT_SPEC)

SIMPLEX_KEY = 'phase_fractions'
SIMPLEX_SOURCES = [f'phase_frac_{p}' for p in PHASES]   # order == PHASES
N_SIMPLEX = len(SIMPLEX_SOURCES)

# Constants the decoder needs in the latent dict. Everything else that is
# fixed (instrument, wavelength, displacement) is a decoder default.
CONSTANT_LATENTS = {'scale_factor': 1.0}
if not SIZE_IS_SAMPLED:
    for _p in PHASES:
        CONSTANT_LATENTS[f'{_p}__crystallite_size'] = 1.0e4

# Default CeO2 instrument profile parameters on the pyFAI 2-theta axis.
INST_NOMINAL = {
    'caglioti_U': 7.109107619235988,
    'caglioti_V': 0.006006909773587591,
    'caglioti_W': 1.5250923663320723,
    'caglioti_X': 0.5190595365670371,
    'caglioti_Y': 0.8152870950438106,
}

U_TO_B = 8.0 * math.pi ** 2      # B_iso = 8 pi^2 U_iso
UM_TO_ANGSTROM = 1.0e4
MUSTRAIN_TO_FRACTIONAL = 1.0e-6


def _phase_of(node_id: str) -> str:
    """'xrdsim:Size_alpha_p00012' -> 'alpha'."""
    parts = node_id.split('_')
    return parts[-2] if len(parts) >= 2 else '?'


def extract_from_kg(kg: dict) -> dict:
    """kg.jsonld (simulate.py, KG v0.5) -> flat dict in DECODER units."""
    out: dict = {}
    sp = kg.get('xrdsim:simulationParameters', {})
    out['wavelength'] = sp.get('xrdsim:wavelength')
    out['source_row'] = sp.get('xrdsim:sourceRow', -1)
    out['scale_factor_kg'] = sp.get('xrdsim:scaleFactorValue')   # diagnostic only
    out['zero_shift'] = sp.get('xrdsim:zeroShift')                # native 2-theta degrees
    out['displace_x'] = sp.get('xrdsim:displaceX', 0.0)
    out['displace_y'] = sp.get('xrdsim:displaceY', 0.0)

    bkg = kg.get('xrdsim:hasBackgroundModel', {})
    bf = bkg.get('xrdsim:backgroundFraction')
    out['bkg_dc'] = bf * BKG_DC_CONST if bf is not None else None
    coeffs = None
    cs = bkg.get('xrdsim:hasBackgroundCoefficient')
    if cs:
        try:
            coeffs = [float(c) for c in str(cs).split(',')]
        except ValueError:
            coeffs = None
    for ci in range(1, N_BKG_COEFFS):
        out[f'bkg_c{ci}_frac'] = (coeffs[ci] / coeffs[0]
                                  if (coeffs and len(coeffs) > ci and coeffs[0] != 0.0) else None)

    spec = kg.get('xrdsim:producedFrom', {})
    for ph in spec.get('xrdsim:hasPhase', []):
        lbl = ph.get('@id', '').replace('xrdsim:Phase_', '').rsplit('_', 1)[0]
        if 'xrdsim:latticeParameterA' in ph:
            out[f'lat_a_{lbl}'] = ph['xrdsim:latticeParameterA']
        if 'xrdsim:latticeParameterC' in ph:
            out[f'lat_c_{lbl}'] = ph['xrdsim:latticeParameterC']
    for pf in spec.get('xrdsim:hasPhaseFraction', []):
        r = pf.get('xrdsim:ofPhase', {})
        lbl = (r.get('@id', '') if isinstance(r, dict) else str(r)).replace('xrdsim:Phase_', '').rsplit('_', 1)[0]
        if 'xrdsim:phaseScaleFraction' in pf:
            out[f'phase_frac_{lbl}'] = pf['xrdsim:phaseScaleFraction']

    for f in kg.get('xrdsim:microstructuralFeatures', []):
        t = f.get('@type', '')
        ph = _phase_of(f.get('@id', ''))
        v = f.get('xrdsim:hasValue')
        if t == 'xrdsim:Microstrain' and v is not None:
            out[f'strain_{ph}'] = v * MUSTRAIN_TO_FRACTIONAL
        elif t == 'xrdsim:CrystalliteSize' and v is not None:
            out[f'size_{ph}'] = v * UM_TO_ANGSTROM
        elif t in ('xrdsim:AtomicDisplacementParameter', 'xrdsim:IsotropicADP') and v is not None:
            out[f'b_iso_{ph}'] = v * U_TO_B
        elif t == 'xrdsim:SphericalHarmonicsTexture':
            for c in f.get('xrdsim:hasSphericalHarmonicsCoefficient', []):
                out[f"sh_{ph}_C({c['xrdsim:harmonicL']},{c['xrdsim:harmonicN']})"] = c['xrdsim:hasValue']
        elif t in ('xrdsim:PreferredOrientation', 'xrdsim:MarchDollaseTexture'):
            out[f'pref_ori_r_{ph}'] = f.get('xrdsim:marchDollaseR')
    return out


def vectorise(raw: dict) -> tuple[np.ndarray, np.ndarray, bool]:
    """raw -> (latent_vector, simplex_vector, ok). Values in decoder units."""
    ok = True
    v = np.zeros(N_LATENT, dtype=np.float64)
    for i, l in enumerate(LATENT_SPEC):
        x = raw.get(l.kg_name)
        if x is None or not np.isfinite(float(x)):
            ok, v[i] = False, np.nan
        else:
            v[i] = float(x)
    sx = np.zeros(N_SIMPLEX, dtype=np.float64)
    for i, n in enumerate(SIMPLEX_SOURCES):
        x = raw.get(n)
        if x is None or not np.isfinite(float(x)):
            ok, sx[i] = False, np.nan
        else:
            sx[i] = float(x)
    tot = sx.sum()
    if ok and tot > 0:
        sx = sx / tot
    return v, sx, ok


def apply_transforms(v: np.ndarray) -> np.ndarray:
    out = np.array(v, dtype=np.float64, copy=True)
    for i, l in enumerate(LATENT_SPEC):
        out[..., i] = l.forward(out[..., i])
    return out


def invert_transforms(v: np.ndarray) -> np.ndarray:
    out = np.array(v, dtype=np.float64, copy=True)
    for i, l in enumerate(LATENT_SPEC):
        out[..., i] = l.inverse(out[..., i])
    return out


def load_kg(path: str | Path) -> dict:
    with open(path) as f:
        return json.load(f)


if __name__ == '__main__':
    print(f'{N_LATENT} scalar latents (decoder keys):')
    for l in LATENT_SPEC:
        pos = ' >0' if l.positive else '   '
        print(f'   {l.key:26s}{pos}  transform={l.transform:8s} <- kg:{l.kg_name}')
    print(f'\nsimplex: {SIMPLEX_KEY} <- {SIMPLEX_SOURCES}')
    print('\nconstants:', CONSTANT_LATENTS)
    print(f'\n2-theta grid: {N_TTH} points, {TTH_GRID[0]:.4f}..{TTH_GRID[-1]:.4f} deg')
