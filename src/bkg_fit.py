#!/usr/bin/env python3
"""
bkg_fit.py -- closed-form scale and Chebyshev background fit for R_wp evaluation.

Given the decoder's peaks-only pattern, the calculated profile is linear in the
overall scale factor and the 7 Chebyshev background coefficients:

    y_calc = s * peaks + sum_j c_j * T_j(2theta)

For any set of physical parameters, weighted least squares gives the (s, c) that
minimise R_wp on the native 2-theta grid (TTH_GRID: 2000 pyFAI bin centres over
3-13 deg, GSAS-II chebyschev-1 basis T_0..T_6). Gradients flow through the linear
solve into the peak profile during label-free adaptation.
"""
from __future__ import annotations

import torch

from xrd_targets import N_BKG_COEFFS
from xrd_forward import cheb_basis_2theta  # noqa: F401  (re-exported)
from xrd_forward import fit_scale_bkg as _fit_scale_bkg

POLA_INSTPRM = 0.99      # instrument_ceo2_pyfai.instprm, Polariz.


def use_instprm_polarization(model, pola: float = POLA_INSTPRM):
    """Verify that the decoder's polarization matches the instrument profile."""
    fm = getattr(model, 'forward_model', model)
    got = float(fm.decoder.pola)
    assert abs(got - pola) < 1e-12, f'decoder pola is {got}, expected {pola}'
    return model


def cheb_basis_q(*args, **kwargs):
    raise RuntimeError('Use cheb_basis_2theta(two_theta, n) on the native 2-theta grid')


def fit_scale_bkg(peaks: torch.Tensor, y_obs: torch.Tensor, w: torch.Tensor,
                  basis: torch.Tensor):
    """Weighted LSQ for scale + background, batched.

    peaks, y_obs, w : (B, M)      basis : (M, K)
    Returns y_calc (B, M), coefficients (B, 1 + K) = [scale, c_0..c_{K-1}].
    """
    return _fit_scale_bkg(peaks, y_obs, w, basis)


def rwp(y_calc: torch.Tensor, y_obs: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    y_calc, y_obs, w = y_calc.double(), y_obs.double(), w.double()
    return torch.sqrt((w * (y_obs - y_calc) ** 2).sum(1)
                      / (w * y_obs ** 2).sum(1).clamp(min=1e-30))


def peaks_only(forward_model, latent: dict) -> torch.Tensor:
    """Decoder pattern with the background switched off (scale pinned at 1)."""
    latent = dict(latent)
    if 'bkg_coeffs' in latent:
        latent['bkg_coeffs'] = torch.zeros_like(latent['bkg_coeffs'])
    return forward_model(latent)['intensity'].double()


def default_basis(forward_model, n: int = N_BKG_COEFFS) -> torch.Tensor:
    """(M, n) chebyschev-1 basis on the forward model's own 2-theta grid."""
    return cheb_basis_2theta(forward_model.two_theta, n)
