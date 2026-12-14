#!/usr/bin/env python3
"""
xrd_forward.py

Wraps SymbolicXRDDecoder2Theta so it can sit inside a training loop:
batched (torch.vmap), evaluated directly on the data's 2-theta grid, and
scale- (and optionally background-) solved in closed form.

Everything stays in 2-theta: the decoder computes on the grid it is given
(the pyFAI bins, or the simulator's grid, which should be the same), so
there is no resampling anywhere. The background basis is GSAS-II's
chebyschev-1 over that same grid.
"""

from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn as nn

from symbolic_xrd_decoder import chebyshev_basis
from xrd_decoder_model import build_ti64_decoder_2theta

# Keys the decoder must be given. Everything else in decoder.latent_keys()
# is optional (defaults: instrument constants, zero displacement, zero SH
# coefficients).
REQUIRED = ('steel__lat_a', 'alpha__lat_a', 'alpha__lat_c', 'beta__lat_a',
            'steel__crystallite_size', 'alpha__crystallite_size', 'beta__crystallite_size',
            'steel__microstrain', 'alpha__microstrain', 'beta__microstrain',
            'steel__b_iso', 'alpha__b_iso', 'beta__b_iso', 'phase_fractions')


class Batched2ThetaForward(nn.Module):
    """latent dict of (B, ...) tensors -> intensity (B, M) on the 2-theta grid."""

    def __init__(self, two_theta_grid: Optional[torch.Tensor] = None,
                 instrument: Optional[dict] = None,
                 texture_model: str = 'SH', sh_orders=(8, 4, 4),
                 limits=None, gonio_radius_mm: float = 200.0,
                 emulate_float32_fcj: bool = True,
                 size_mx: float = 1.0, mustrain_mx: float = 0.0):
        super().__init__()
        self.decoder = build_ti64_decoder_2theta(
            two_theta_grid=two_theta_grid, instrument=instrument,
            texture_model=texture_model, sh_orders=sh_orders, limits=limits,
            gonio_radius_mm=gonio_radius_mm, emulate_float32_fcj=emulate_float32_fcj,
            size_mx=size_mx, mustrain_mx=mustrain_mx)
        self.latent_order = self.decoder.latent_keys()

    @property
    def two_theta(self) -> torch.Tensor:
        return self.decoder.two_theta_grid

    def forward(self, latent: Dict[str, torch.Tensor], y_obs: Optional[torch.Tensor] = None):
        """
        latent : dict of (B,) / (B, 3) / (B, n_bkg) tensors (decoder units)
        y_obs  : (B, M) observed intensity on the same grid, optional; when
                 given, the least-squares scale is applied to the result.
        Returns {'intensity': (B, M)} (+ 'scale' (B, 1) with y_obs).
        """
        missing = [k for k in REQUIRED if k not in latent]
        if missing:
            raise KeyError(f'latent dict missing decoder keys: {missing}')
        keys = [k for k in self.latent_order if k in latent]
        dtype = self.decoder.two_theta_grid.dtype
        vals = tuple(latent[k].to(dtype) for k in keys)

        def single(*v):
            return self.decoder(dict(zip(keys, v)))['intensity']

        y = torch.vmap(single)(*vals)                      # (B, M)
        out = {'intensity': y}
        if y_obs is not None:
            yo = y_obs.to(dtype)
            s = (y * yo).sum(1, keepdim=True) / (y * y).sum(1, keepdim=True).clamp(min=1e-30)
            out['scale'] = s
            out['intensity'] = y * s
        return out


def cheb_basis_2theta(two_theta: torch.Tensor, n: int = 7) -> torch.Tensor:
    """(M, n) chebyschev-1 basis over the 2-theta grid (GSAS-II's)."""
    return chebyshev_basis(two_theta.to(torch.float64), n).T


def fit_scale_bkg(peaks: torch.Tensor, y_obs: torch.Tensor, w: torch.Tensor,
                  basis: torch.Tensor):
    """Weighted least squares for scale + background, batched and
    differentiable. peaks, y_obs, w: (B, M); basis: (M, K). Returns the
    calculated pattern (B, M) and the coefficients (B, 1 + K)."""
    peaks, y_obs, w = peaks.double(), y_obs.double(), w.double()
    B = peaks.shape[0]
    A = torch.cat([peaks.unsqueeze(-1), basis.to(peaks).unsqueeze(0).expand(B, -1, -1)], dim=-1)
    wn = w / w.mean(dim=1, keepdim=True).clamp(min=1e-300)
    Aw = A * wn.unsqueeze(-1)
    M = Aw.transpose(1, 2) @ A
    b = Aw.transpose(1, 2) @ y_obs.unsqueeze(-1)
    d = M.diagonal(dim1=1, dim2=2).clamp(min=1e-300).sqrt()
    Ms = M / (d.unsqueeze(2) * d.unsqueeze(1))
    Ms = Ms + 1e-12 * torch.eye(Ms.shape[-1], dtype=Ms.dtype, device=Ms.device)
    coef = torch.linalg.solve(Ms, b / d.unsqueeze(-1)) / d.unsqueeze(-1)
    return (A @ coef).squeeze(-1), coef.squeeze(-1)


def profile_weights(y_obs: torch.Tensor, counts: float | None = None,
                    sigma_gauss: float | None = None,
                    esd: torch.Tensor | None = None) -> torch.Tensor:
    if esd is not None:
        return 1.0 / esd.clamp(min=1e-12) ** 2
    var = torch.zeros_like(y_obs)
    if counts:
        var = var + y_obs.clamp(min=0) / float(counts)
    if sigma_gauss:
        var = var + float(sigma_gauss) ** 2
    if not counts and not sigma_gauss:
        var = y_obs.clamp(min=1e-6)
    return 1.0 / var.clamp(min=1e-30)


def rwp(y_pred: torch.Tensor, y_obs: torch.Tensor,
        weights: torch.Tensor | None = None,
        counts: float | None = None,
        sigma_gauss: float | None = None,
        esd: torch.Tensor | None = None) -> torch.Tensor:
    if weights is None:
        weights = profile_weights(y_obs, counts, sigma_gauss, esd)
    num = (weights * (y_obs - y_pred) ** 2).sum(dim=1)
    den = (weights * y_obs ** 2).sum(dim=1).clamp(min=1e-30)
    return torch.sqrt(num / den)
