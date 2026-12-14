#!/usr/bin/env python3
"""
xrd_model.py

ConvNeXt-1D encoder mapping a normalised 2000-bin pattern (1, n_q) to physical
decoder latents.

Architecture:
  A stride-4 stem followed by four ConvNeXt-1D stages (kernel size 7, stride-2
  downsampling between stages) yields ~62 tokens across TTH_GRID (3-13 deg).
  Instead of global average pooling -- which discards peak positions along
  2-theta -- tokens are average-pooled into pool_tokens (16) ordered angular
  segments and flattened before the regression trunk (pool_tokens=0 restores
  global pooling).

Heads:
  scalar  -> N_LATENT regressions on standardised (and optionally log-scaled)
             targets trained with SmoothL1 loss.
  simplex -> 3 logits passed through softmax for the phase scale fractions,
             enforcing closure at every step.

Physics loss and metrics:
  When recon_weight > 0, predicted latents are mapped to physical units and
  evaluated directly on TTH_GRID through xrd_forward.Batched2ThetaForward
  (fixed CeO2 instrument calibration) using the weighted profile R-factor R_wp.
  Validation MAEs are logged in physical units.
"""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import lightning as L
except ImportError:                                  # pragma: no cover
    import pytorch_lightning as L                    # type: ignore

from xrd_forward import profile_weights, rwp
from xrd_targets import (
    CONSTANT_LATENTS, LATENT_SPEC, N_BKG_COEFFS, N_LATENT, N_SIMPLEX,
    PHASES, SIMPLEX_KEY, TTH_GRID,
)


class LayerNorm1d(nn.Module):
    """LayerNorm over the channel dim for (B, C, L) tensors."""

    def __init__(self, c, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(c))
        self.bias = nn.Parameter(torch.zeros(c))
        self.eps = eps

    def forward(self, x):
        u = x.mean(1, keepdim=True)
        s = (x - u).pow(2).mean(1, keepdim=True)
        x = (x - u) / torch.sqrt(s + self.eps)
        return self.weight[:, None] * x + self.bias[:, None]


class DropPath(nn.Module):
    def __init__(self, p=0.0):
        super().__init__()
        self.p = p

    def forward(self, x):
        if self.p == 0.0 or not self.training:
            return x
        keep = 1 - self.p
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        mask = keep + torch.rand(shape, dtype=x.dtype, device=x.device)
        return x.div(keep) * mask.floor_()


class ConvNeXtBlock1d(nn.Module):
    """Depthwise 7 -> LN -> PW expand 4x -> GELU -> PW back, + layer scale."""

    def __init__(self, dim, drop_path=0.0, ls_init=1e-6):
        super().__init__()
        self.dwconv = nn.Conv1d(dim, dim, kernel_size=7, padding=3, groups=dim)
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.pwconv1 = nn.Linear(dim, 4 * dim)
        self.act = nn.GELU()
        self.pwconv2 = nn.Linear(4 * dim, dim)
        self.gamma = nn.Parameter(ls_init * torch.ones(dim)) if ls_init > 0 else None
        self.drop_path = DropPath(drop_path)

    def forward(self, x):
        inp = x
        x = self.dwconv(x)
        x = x.permute(0, 2, 1)              # (B, L, C) for LN/Linear
        x = self.norm(x)
        x = self.pwconv1(x)
        x = self.act(x)
        x = self.pwconv2(x)
        if self.gamma is not None:
            x = self.gamma * x
        x = x.permute(0, 2, 1)              # back to (B, C, L)
        return inp + self.drop_path(x)


class ConvNeXt1d(nn.Module):
    def __init__(self, in_ch=1, depths=(3, 3, 9, 3),
                 dims=(64, 128, 256, 512), drop_path_rate=0.1, pool_tokens=16):
        super().__init__()
        self.downsample_layers = nn.ModuleList()
        stem = nn.Sequential(
            nn.Conv1d(in_ch, dims[0], kernel_size=8, stride=4, padding=2),
            LayerNorm1d(dims[0]),
        )
        self.downsample_layers.append(stem)
        for i in range(3):
            self.downsample_layers.append(nn.Sequential(
                LayerNorm1d(dims[i]),
                nn.Conv1d(dims[i], dims[i + 1], kernel_size=2, stride=2),
            ))

        dpr = np.linspace(0, drop_path_rate, sum(depths)).tolist()
        self.stages = nn.ModuleList()
        cur = 0
        for i in range(4):
            self.stages.append(nn.Sequential(*[
                ConvNeXtBlock1d(dims[i], drop_path=dpr[cur + j])
                for j in range(depths[i])
            ]))
            cur += depths[i]

        self.pool_tokens = int(pool_tokens)
        if self.pool_tokens > 0:                # position-preserving pool
            self.pool = nn.AdaptiveAvgPool1d(self.pool_tokens)
            self.out_dim = dims[-1] * self.pool_tokens
        else:                                   # global average pool
            self.pool = None
            self.out_dim = dims[-1]
        self.norm = nn.LayerNorm(self.out_dim, eps=1e-6)

    def forward(self, x):
        for i in range(4):
            x = self.downsample_layers[i](x)
            x = self.stages[i](x)
        if self.pool is not None:
            return self.norm(self.pool(x).flatten(1))   # (B, C * pool_tokens)
        return self.norm(x.mean(dim=-1))     # global average pool


class XRDEncoder(nn.Module):
    def __init__(self, n_q=2000, cond_dim=0, depths=(3, 3, 9, 3),
                 dims=(64, 128, 256, 512), drop_path_rate=0.1, head_hidden=512,
                 pool_tokens=16):
        super().__init__()
        self.backbone = ConvNeXt1d(1, depths, dims, drop_path_rate, pool_tokens)
        feat = self.backbone.out_dim + cond_dim
        self.cond_dim = cond_dim

        self.trunk = nn.Sequential(
            nn.Linear(feat, head_hidden), nn.GELU(),
            nn.LayerNorm(head_hidden),
        )
        self.head_scalar = nn.Linear(head_hidden, N_LATENT)
        self.head_simplex = nn.Linear(head_hidden, N_SIMPLEX)

    def forward(self, x, cond=None):
        f = self.backbone(x)
        if self.cond_dim and cond is not None:
            f = torch.cat([f, cond], dim=-1)
        # The output layers run in float32 even under mixed precision: a
        # bf16 output (8-bit mantissa) would quantise each standardised
        # parameter to ~0.4% of its spread before it reaches the decoder.
        with torch.autocast(device_type=f.device.type, enabled=False):
            h = self.trunk(f.float())
            return self.head_scalar(h), self.head_simplex(h)


class LitXRDEncoder(L.LightningModule):
    def __init__(self, n_q=2000, cond_dim=0, lr=3e-4, weight_decay=0.05,
                 simplex_weight=1.0, depths=(3, 3, 9, 3),
                 dims=(64, 128, 256, 512), drop_path_rate=0.1,
                 warmup_epochs=5, max_epochs=100,
                 recon_weight=0.0, recon_warmup_epochs=10, recon_subset=16,
                 tth_grid=None,
                 rwp_counts=None, rwp_sigma_gauss=None,
                 scalar_mu=None, scalar_sd=None, latent_weights=False,
                 n_2theta=None, q_grid=None, pool_tokens=16):
        super().__init__()
        # scalar_mu/scalar_sd are excluded from hparams deliberately: they'd
        # be pickled as numpy arrays, and PyTorch >=2.6 loads checkpoints with
        # weights_only=True by default, which rejects numpy globals and makes
        # the checkpoint unloadable. They're registered as buffers below, so
        # they still travel with the checkpoint (as tensors) and a loaded
        # model can still invert its own predictions unaided.
        # tth_grid is likewise rebuilt as TTH_GRID rather than pickled in hparams.
        if q_grid is not None or n_2theta is not None:
            raise ValueError('q_grid / n_2theta are gone: the decoder evaluates on the data\'s '
                             '2-theta grid. Pass tth_grid (or nothing: TTH_GRID).')
        self.save_hyperparameters(ignore=['scalar_mu', 'scalar_sd', 'tth_grid',
                                          'q_grid', 'n_2theta'])
        self.net = XRDEncoder(n_q, cond_dim, depths, dims, drop_path_rate,
                              pool_tokens=pool_tokens)
        # Non-finite-gradient guard (see _sanitize_grad, on_before_optimizer_step).
        self._recon_bad_grads = 0      # decoder-gradient entries zeroed this step
        self._bad_steps = 0            # consecutive optimizer steps skipped
        # Standardisation stats, kept on-module so physical-unit metrics work
        # at validation time and so a loaded checkpoint can invert its own
        # predictions without needing the datamodule.
        mu = np.zeros(N_LATENT) if scalar_mu is None else np.asarray(scalar_mu)
        sd = np.ones(N_LATENT) if scalar_sd is None else np.asarray(scalar_sd)
        self.register_buffer('mu', torch.tensor(mu, dtype=torch.float32))
        self.register_buffer('sd', torch.tensor(sd, dtype=torch.float32))

        # Optional per-latent weights for loss_sc (down-weights background
        # ratios, up-weights texture and broadening); latent_weights=False gives
        # uniform weighting across all scalar targets.
        _W = {'beta__C(4,1)': 4.0, 'beta__microstrain': 2.0,
              'alpha__microstrain': 2.0, 'beta__lat_a': 1.5}
        _w = torch.tensor(
            [(_W.get(l.key, 0.25 if l.key.startswith('__bkg_c') else 1.0)
              if latent_weights else 1.0)
             for l in LATENT_SPEC], dtype=torch.float32)
        self.register_buffer('latent_w', _w / _w.mean())

        # Physics forward model. Only built when actually used -- it holds
        # reflection tables and is pure overhead for a supervised-only run.
        self.forward_model = None
        if recon_weight > 0.0:
            tth = np.asarray(TTH_GRID if tth_grid is None else tth_grid, dtype=np.float64)
            if tth.shape != TTH_GRID.shape or np.abs(tth - TTH_GRID).max() > 1e-9:
                raise ValueError('tth_grid must be TTH_GRID: the corpus, the real data '
                                 'and the decoder share that one grid')
            from xrd_forward import Batched2ThetaForward
            # Decoder defaults: CeO2 instrument (Polariz. 0.99), wavelength
            # 0.1839, limits = grid ends, SH texture (8, 4, 4), Lorentzian
            # size, Gaussian microstrain -- what simulate.py / ti64_sampling_prior.py use.
            self.forward_model = Batched2ThetaForward(
                two_theta_grid=torch.as_tensor(tth, dtype=torch.float64))

    def forward(self, x, cond=None):
        return self.net(x, cond)

    @torch.no_grad()
    def _log_pattern_images(self, batch, p_sc, logits):
        """Log observed vs calculated overlays for two validation patterns."""
        if self.forward_model is None or self.current_epoch % 10:
            return
        tb = next((lg.experiment for lg in self.loggers
                   if lg.__class__.__name__ == 'TensorBoardLogger'), None)
        if tb is None or self.global_rank != 0:
            return
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        yo = batch['x'][:2].squeeze(1)
        latent = self.to_latent_dict(p_sc[:2], logits[:2])
        with torch.autocast(device_type=yo.device.type, enabled=False):
            out = self.forward_model(latent, y_obs=yo)
        yp = out['intensity'].float().cpu().numpy()
        yo = yo.float().cpu().numpy()
        tt = self.forward_model.two_theta.cpu().numpy()
        fig, ax = plt.subplots(2, 1, figsize=(11, 7), sharex=True)
        for k in range(2):
            ax[k].plot(tt, yo[k], lw=0.8, label='obs')
            ax[k].plot(tt, yp[k], lw=0.8, label='calc')
            ax[k].plot(tt, yo[k] - yp[k] - 0.15, lw=0.6, label='diff')
            ax[k].legend(fontsize=7)
        ax[-1].set_xlabel('2-theta (deg)')
        tb.add_figure('recon', fig, global_step=self.global_step)
        plt.close(fig)

    @torch.no_grad()
    def _denorm(self, p_sc):
        return p_sc * self.sd + self.mu

    def to_latent_dict(self, p_sc, logits, wavelength=None) -> dict:
        """Encoder output -> the decoder's latent dict, ready to call.

        No adapter, no unit conversion: the KG was already parsed into
        decoder units, so this only undoes standardisation, undoes the log
        transform, enforces the positivity the decoder's contract requires,
        and assembles the two composite entries (phase_fractions,
        bkg_coeffs). Differentiable throughout, so it can sit inside a
        reconstruction loss.

        Positivity is enforced by construction rather than hoped for:
        exp() for log-transformed entries, clamp(min=1e-6) on physical scale
        for the rest that the contract marks > 0. A negative lattice parameter
        or microstrain reaching the decoder would produce NaNs, not a large loss.
        """
        v = p_sc * self.sd + self.mu
        out: dict = {}
        bkg_dc = None
        bkg_ratios = [None] * (N_BKG_COEFFS - 1)

        for i, l in enumerate(LATENT_SPEC):
            xi = v[..., i]
            if l.transform == 'log':
                xi = torch.exp(xi)
            elif l.positive:
                xi = xi.clamp(min=1e-6)
            if l.key == '__bkg_dc':
                bkg_dc = xi
            elif l.key.startswith('__bkg_c'):
                bkg_ratios[int(l.key[-1]) - 1] = xi
            else:
                out[l.key] = xi

        out[SIMPLEX_KEY] = F.softmax(logits, dim=-1)

        # Chebyshev coefficients at the scale=1 convention: [dc, c1*dc, ...].
        # Built from the predicted DC term and ratios so the background-to-
        # peak ratio is preserved without needing the (unidentifiable)
        # absolute scale factor.
        coeffs = [bkg_dc] + [r * bkg_dc for r in bkg_ratios]
        out['bkg_coeffs'] = torch.stack(coeffs, dim=-1)

        # Zero-variance entries the decoder's contract still requires.
        ref = out[SIMPLEX_KEY]
        for k, val in CONSTANT_LATENTS.items():
            out[k] = torch.full(ref.shape[:-1], float(val),
                                dtype=ref.dtype, device=ref.device)

        # Wavelength is fixed experimentally (the decoder's CeO2 calibration
        # default); an explicit per-sample value overrides when given.
        if wavelength is not None:
            out['wavelength'] = wavelength.to(ref.dtype)
        return out

    def _recon_lambda(self) -> float:
        """Ramp lambda from 0 over `recon_warmup_epochs`.

        Early predictions are near-random, so supervised training runs first
        before ramping in the physics reconstruction term.
        """
        w = self.hparams.recon_warmup_epochs
        if self.hparams.recon_weight <= 0.0:
            return 0.0
        if w <= 0:
            return float(self.hparams.recon_weight)
        frac = min(max((self.current_epoch - w) / max(w, 1), 0.0), 1.0)
        return float(self.hparams.recon_weight) * frac

    def _recon_loss(self, p_sc, logits, batch):
        """Physics reconstruction term.

        Applied to a random SUBSET of the batch (recon_subset). The forward
        model costs ~100 ms/sample under vmap, orders of magnitude more than
        the encoder itself, and this term is a regulariser plus the route to
        unlabelled real data -- not the primary signal. A subset gets most
        of the benefit at a fraction of the cost.
        """
        y_obs = batch['x'].squeeze(1)                 # (B, n_q)
        B = y_obs.shape[0]
        k = min(self.hparams.recon_subset, B)
        sel = torch.randperm(B, device=y_obs.device)[:k]

        p_in, lg_in = p_sc[sel].float(), logits[sel].float()
        if torch.is_grad_enabled() and p_in.requires_grad:
            p_in.register_hook(self._sanitize_grad)
            lg_in.register_hook(self._sanitize_grad)
        latent = self.to_latent_dict(p_in, lg_in)
        # The decoder is float64 physics: Bragg's law, structure factors,
        # Voigt profiles. Under a mixed-precision Trainer this step runs in
        # autocast, which can downcast some ops -- and a silently low-precision
        # peak position is a wrong peak position. Only this block opts out.
        with torch.autocast(device_type=y_obs.device.type, enabled=False):
            out = self.forward_model(latent, y_obs=y_obs[sel])
            y_pred = out['intensity']                     # float64
            yo = y_obs[sel].to(y_pred.dtype)
            # Weights from the noise model that generated each pattern, so
            # this is the statistically weighted residual of a Rietveld fit.
            if 'noise_C' in batch and bool((batch['noise_C'][sel] > 0).all()):
                C = batch['noise_C'][sel].to(yo.dtype).unsqueeze(1)
                sg = batch['noise_sigma'][sel].to(yo.dtype).unsqueeze(1)
                w = 1.0 / (yo.clamp(min=0) / C + sg ** 2).clamp(min=1e-30)
            else:
                w = profile_weights(yo, self.hparams.rwp_counts,
                                    self.hparams.rwp_sigma_gauss)
            # The loss IS the weighted profile R-factor, per pattern, averaged
            # over the batch -- the same quantity the label-free adaptation
            # minimises and the one reported as val/rwp. It is scale-free and
            # bounded (~1 for a pattern with no peaks right), so a badly
            # predicted pattern cannot dominate, and it is O(0.1) at a decent
            # fit, comparable to the parameter loss. (A Huber loss on the raw
            # intensities, which are normalised to 1, is ~1e-4 and contributes
            # nothing to the gradient.)
            r_per = rwp(y_pred, yo, weights=w)
            loss = r_per.mean().float()
        return loss, loss.detach()

    def _sanitize_grad(self, g):
        """Backward hook on the latents entering the decoder: replaces any
        non-finite gradient entry with 0 and counts it, so one pathological
        prediction cannot poison the whole step."""
        bad = ~torch.isfinite(g)
        if bad.any():
            self._recon_bad_grads += int(bad.sum())
            g = torch.where(bad, torch.zeros_like(g), g)
        return g

    def on_before_optimizer_step(self, optimizer):
        """Runs after backward (and after AMP unscaling), before the step.

        If any parameter gradient is non-finite the step is skipped -- grads
        set to None, which AdamW treats as "no update" -- instead of writing
        NaN into the weights. Every skip is logged, and a run that keeps
        skipping is stopped loudly: a mixed-precision GradScaler skips such
        steps SILENTLY, and halving its scale on every skip eventually
        freezes training for good while the logs look normal.
        """
        params = [p for p in self.parameters() if p.grad is not None]
        if not params:
            return
        norms = torch.stack([p.grad.detach().float().norm() for p in params])
        finite = bool(torch.isfinite(norms).all())
        self.log('train/grad_norm', norms.norm() if finite else torch.tensor(float('nan')),
                 on_step=True, on_epoch=False)
        self.log('train/recon_bad_grads', float(self._recon_bad_grads),
                 on_step=True, on_epoch=False)
        self._recon_bad_grads = 0
        scaler = getattr(getattr(self.trainer, 'precision_plugin', None), 'scaler', None)
        if scaler is not None:
            self.log('train/amp_scale', float(scaler.get_scale()), on_step=True, on_epoch=False)
        if finite:
            self._bad_steps = 0
            return
        names = [n for n, p in self.named_parameters()
                 if p.grad is not None and not torch.isfinite(p.grad).all()]
        for p in params:
            p.grad = None
        self._bad_steps += 1
        self.log('train/skipped_steps', float(self._bad_steps), on_step=True, on_epoch=False)
        print(f'[step {self.global_step}] non-finite gradients in {len(names)} tensors '
              f'(first: {names[:3]}); step skipped ({self._bad_steps} in a row)', flush=True)
        if self._bad_steps >= 20:
            raise RuntimeError(
                f'{self._bad_steps} consecutive optimizer steps had non-finite gradients '
                f'(e.g. {names[:3]}). Training is not progressing; stopping.')

    def _step(self, batch, stage):
        x = batch['x']
        cond = batch.get('cond')
        y_sc = batch['y_scalar']
        y_sx = batch['y_simplex']

        p_sc, logits = self(x, cond)
        p_sx = F.softmax(logits, dim=-1)

        loss_sc_raw = F.smooth_l1_loss(p_sc, y_sc, reduction='none')
        loss_sc = (self.latent_w * loss_sc_raw).mean()
        # MSE on the simplex (not cross-entropy): the targets are continuous
        # fractions, not class labels, and several are legitimately ~1e-6.
        loss_sx = F.mse_loss(p_sx, y_sx)
        loss_sup = loss_sc + self.hparams.simplex_weight * loss_sx
        loss = loss_sup

        bs = x.size(0)
        lam = self._recon_lambda()
        if self.forward_model is not None and lam > 0.0:
            loss_rec, r = self._recon_loss(p_sc, logits, batch)
            loss = loss + lam * loss_rec
            self.log(f'{stage}/loss_recon', loss_rec, batch_size=bs)
            self.log(f'{stage}/rwp', r, prog_bar=(stage == 'val'), batch_size=bs)
            self.log('recon_lambda', lam, batch_size=bs)

        self.log(f'{stage}/loss', loss, prog_bar=True, batch_size=bs)
        self.log(f'{stage}/loss_scalar', loss_sc, batch_size=bs)
        self.log(f'{stage}/loss_scalar_unw', loss_sc_raw.mean(), batch_size=bs)
        self.log(f'{stage}/loss_simplex', loss_sx, batch_size=bs)
        self.log(f'{stage}/loss_sup', loss_sup, prog_bar=(stage == 'val'),
                 batch_size=bs)

        if stage == 'val':
            self._log_physical(p_sc, y_sc, p_sx, y_sx, bs)
            self._log_pattern_images(batch, p_sc, logits)
        return loss

    @torch.no_grad()
    def _log_physical(self, p_sc, y_sc, p_sx, y_sx, bs):
        """Per-target MAE in physical units.

        A standardised MAE hides which latents are actually bad. The decoder
        cares about Angstroms and microstrain, so report those.
        """
        p = p_sc * self.sd + self.mu
        y = y_sc * self.sd + self.mu
        for i, t in enumerate(LATENT_SPEC):
            pi, yi = p[:, i], y[:, i]
            if t.transform == 'log':
                pi, yi = torch.exp(pi), torch.exp(yi)
                # relative error is the meaningful scale for log targets
                self.log(f'val_mape/{t.key}',
                         ((pi - yi).abs() / yi.clamp(min=1e-12)).mean(),
                         batch_size=bs)
            self.log(f'val_mae/{t.key}', (pi - yi).abs().mean(), batch_size=bs)
        for i, n in enumerate(PHASES):
            self.log(f'val_mae/phase_frac_{n}',
                     (p_sx[:, i] - y_sx[:, i]).abs().mean(), batch_size=bs)

    def training_step(self, b, _):
        return self._step(b, 'train')

    def validation_step(self, b, _):
        return self._step(b, 'val')

    def test_step(self, b, _):
        return self._step(b, 'test')

    def configure_optimizers(self):
        # No weight decay on norms/biases -- standard for ConvNeXt, and it
        # matters more here than usual because layer-scale gammas start at
        # 1e-6 and decay would crush them.
        decay, no_decay = [], []
        for n, p in self.named_parameters():
            if not p.requires_grad:
                continue
            (no_decay if p.ndim <= 1 else decay).append(p)
        opt = torch.optim.AdamW(
            [{'params': decay, 'weight_decay': self.hparams.weight_decay},
             {'params': no_decay, 'weight_decay': 0.0}],
            lr=self.hparams.lr, betas=(0.9, 0.999),
        )
        warm, total = self.hparams.warmup_epochs, self.hparams.max_epochs

        def lr_fn(ep):
            # Must return a plain Python float, not np.float64: the value
            # lands in the scheduler's _last_lr, which gets pickled into the
            # checkpoint, and PyTorch >=2.6's weights_only=True loader
            # rejects numpy scalars -- making the checkpoint unloadable.
            if ep < warm:
                return float(ep + 1) / float(max(warm, 1))
            prog = (ep - warm) / max(total - warm, 1)
            return float(0.5 * (1.0 + math.cos(math.pi * min(prog, 1.0))))

        return {
            'optimizer': opt,
            'lr_scheduler': {
                'scheduler': torch.optim.lr_scheduler.LambdaLR(opt, lr_fn),
                'interval': 'epoch',
            },
        }