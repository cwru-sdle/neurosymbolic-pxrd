#!/usr/bin/env python3
"""
xrd_data.py

Dataset + LightningDataModule for the simulated Ti-6Al-4V corpus.

1. Input channel: column 1 only (max-normalised intensity).
   Each pattern.npy has shape (2000, 3) = [two_theta_deg, intensity_norm,
   background_norm] on TTH_GRID (2000 pyFAI bin centres over 3-13 deg).
   Column 0 is the shared grid; column 2 is the noiseless background, which
   is unavailable at experimental inference. Only column 1 enters the network.

2. Group-aware splitting (source_row).
   In the label-free prior corpus (simulate.py), patterns are sampled
   independently (source_row == -1) and each receives a unique singleton group.
   If a corpus contains sibling perturbations of shared rows (source_row >= 0),
   grouped_split keeps siblings in the same train/val/test split.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

try:
    import lightning as L
except ImportError:                                  # pragma: no cover
    import pytorch_lightning as L                    # type: ignore

from xrd_targets import (
    LATENT_KEYS, N_LATENT, N_SIMPLEX, SIMPLEX_SOURCES, TTH_GRID,
    apply_transforms, extract_from_kg, load_kg, vectorise,
)

# Wavelength is a fixed decoder constant (0.1839 A from the CeO2 calibration),
# not an encoder input or predicted latent. Set WAVELENGTH_ROLE = 'input' only
# for multi-wavelength corpora.
WAVELENGTH_ROLE = 'fixed'


# Cache building

def build_cache(patterns_dir: Path, kg_dir: Path, cache_path: Path,
                n_expect: int | None = None, verbose: bool = True,
                compress: bool = True, report_every: int = 2000) -> None:
    """Walk the corpus once and pack it into a single .npz.

    Stat-ing and JSON-parsing 100k small files every epoch is far slower
    than the forward pass; this makes epochs IO-free.

    Every pattern must be on TTH_GRID exactly (GSAS-II simulates on those
    points; integrate_real.py writes the real data on the same bins). The
    patterns are used as they are: no resampling, no stride.
    """
    pdirs = sorted(patterns_dir.glob('pattern_*'))
    if not pdirs:
        raise SystemExit(f'No pattern_* dirs under {patterns_dir}')

    X, SC, SX, GROUP, WL, PIDS = [], [], [], [], [], []
    n_dropped = 0
    tth_ref = None

    import time
    t0 = time.time()
    for n_seen, d in enumerate(pdirs, 1):
        if verbose and report_every and n_seen % report_every == 0:
            el = time.time() - t0
            rate = n_seen / max(el, 1e-9)
            eta = (len(pdirs) - n_seen) / max(rate, 1e-9)
            print(f'  {n_seen}/{len(pdirs)}  {rate:.0f}/s  '
                  f'elapsed {el/60:.1f} min  eta {eta/60:.1f} min',
                  flush=True)
        pid = d.name
        npy = d / 'pattern.npy'
        kgp = kg_dir / pid / 'kg.jsonld'
        if not kgp.exists():                       # both-in-one-folder layout
            kgp = d / 'kg.jsonld'
        if not (npy.exists() and kgp.exists()):
            n_dropped += 1
            continue

        arr = np.load(npy)
        if arr.ndim != 2 or arr.shape[1] != 3:
            n_dropped += 1
            continue

        tth, inten = arr[:, 0], arr[:, 1]
        if tth_ref is None:
            if tth.shape != TTH_GRID.shape or np.abs(tth - TTH_GRID).max() > 1e-9:
                raise SystemExit(
                    f'{pid}: 2-theta grid is not TTH_GRID ({len(TTH_GRID)} pyFAI bin '
                    f'centres, {TTH_GRID[0]:.4f}-{TTH_GRID[-1]:.4f} deg). Re-simulate '
                    f'with simulate.py; nothing is resampled here.')
            tth_ref = tth.copy()
        elif tth.shape != tth_ref.shape or not np.allclose(tth, tth_ref, atol=1e-9):
            # A varying grid would make a bare intensity vector meaningless.
            raise SystemExit(
                f'{pid}: 2-theta grid differs from the first pattern. Every '
                f'pattern must share one grid.'
            )
        if not np.all(np.isfinite(inten)):
            n_dropped += 1
            continue

        raw = extract_from_kg(load_kg(kgp))
        sc, sx, ok = vectorise(raw)
        if not ok:
            n_dropped += 1
            continue

        wl = raw.get('wavelength')
        if WAVELENGTH_ROLE == 'input' and (wl is None or not np.isfinite(float(wl))):
            n_dropped += 1
            continue

        src = int(raw.get('source_row', -1) or -1)
        # -1 == pure LHS -> unique singleton group (see module docstring).
        GROUP.append(src if src >= 0 else -(len(GROUP) + 1_000_000))

        X.append(inten.astype(np.float32))
        SC.append(sc)
        SX.append(sx)
        WL.append(float(wl) if wl is not None else np.nan)
        PIDS.append(pid)

    if not X:
        raise SystemExit('No usable patterns found.')

    X = np.stack(X)
    SC = np.stack(SC)
    SX = np.stack(SX)
    GROUP = np.asarray(GROUP, dtype=np.int64)
    WL = np.asarray(WL, dtype=np.float64)

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    # X alone is N x 2000 float32 (~400 MB at 50k); compress=False trades ~2x
    # disk space for faster writes.
    saver = np.savez_compressed if compress else np.savez
    saver(
        cache_path, X=X, SC=SC, SX=SX, GROUP=GROUP, WL=WL,
        tth=tth_ref, pids=np.array(PIDS),
        latent_keys=np.array(LATENT_KEYS),
        simplex_names=np.array(SIMPLEX_SOURCES),
    )
    if verbose:
        n_boot = int((GROUP >= 0).sum())
        print(f'cached {len(X)} patterns -> {cache_path}')
        print(f'  dropped        : {n_dropped}')
        dt = (tth_ref[-1] - tth_ref[0]) / max(len(tth_ref) - 1, 1)
        print(f'  2-theta grid   : {len(tth_ref)} pts '
              f'[{tth_ref[0]:.4f}, {tth_ref[-1]:.4f}] deg  step={dt:.4f}')
        print(f'  wavelength(s)  : {np.unique(np.round(WL, 8))}')
        print(f'  bootstrapped   : {n_boot} ({n_boot/len(X):.1%}), '
              f'{len(X)-n_boot} pure LHS')
        print(f'  distinct groups: {len(np.unique(GROUP))}')
        if n_expect is not None and len(X) != n_expect:
            print(f'  WARNING: expected {n_expect}, cached {len(X)}')


# Grouped split

def grouped_split(groups: np.ndarray, val_frac=0.1, test_frac=0.1, seed=42):
    """Split INDICES so no group straddles a boundary.

    Splits at the group level then maps back to sample indices, so the
    realised sample fractions are only approximately the requested ones
    (groups differ in size). That is the correct trade: exact fractions
    with leakage would be worse than approximate fractions without.
    """
    rng = np.random.default_rng(seed)
    uniq = np.unique(groups)
    rng.shuffle(uniq)

    n_val = int(round(len(uniq) * val_frac))
    n_test = int(round(len(uniq) * test_frac))
    val_g = set(uniq[:n_val].tolist())
    test_g = set(uniq[n_val:n_val + n_test].tolist())

    idx_tr, idx_va, idx_te = [], [], []
    for i, g in enumerate(groups):
        if g in val_g:
            idx_va.append(i)
        elif g in test_g:
            idx_te.append(i)
        else:
            idx_tr.append(i)
    return np.array(idx_tr), np.array(idx_va), np.array(idx_te)


# Dataset

class NoiseConfig:
    """Two-component spatially correlated noise augmentation at load time.

    simulate.py stores analytic, noise-free GSAS-II profiles so fresh noise
    realisations can be drawn every training epoch (and deterministically per
    sample index for val/test).

    Area-detector rings integrated with pyFAI sum hundreds of pixels per 2-theta
    bin, giving both counting (Poisson-like, variance y/C) and additive Gaussian
    readout/integration components (cf. Andrejevic et al., AlphaDiffract). Full
    pixel splitting and the detector point-spread function correlate adjacent
    0.005 deg bins over a correlation length ell (bins), modelled by convolving
    with a unit-norm Gaussian kernel so marginal variance stays y/C + sigma^2.

    Patterns are renormalised by their maximum only (never min-max), preserving
    the background-to-peak ratio. apply() optionally returns (C, sigma) on the
    renormalised scale so the physics loss uses each pattern's exact inverse
    noise variance.
    """

    def __init__(self, enabled=False, counts_lo=1e3, counts_hi=1e6,
                 gauss_lo=0.0, gauss_hi=0.0,
                 deterministic=False, seed=0, corr=None, corr_len=None):
        self.enabled = enabled
        self.kernel = self.kernel_from_rho(corr) if corr else None
        self.corr_len = tuple(corr_len) if corr_len else None
        self.counts_lo = float(counts_lo)
        self.counts_hi = float(counts_hi)
        self.gauss_lo = float(gauss_lo)
        self.gauss_hi = float(gauss_hi)
        self.deterministic = deterministic   # fixed noise per index (val/test)
        self.seed = int(seed)

    @staticmethod
    def kernel_from_rho(rho, half=8):
        nf = 512
        fr = np.arange(nf) / nf
        S = 1 + 2 * sum(r * np.cos(2 * np.pi * fr * k) for k, r in enumerate(rho, start=1))
        k = np.real(np.fft.ifft(np.sqrt(np.clip(S, 0, None))))
        k = np.concatenate([k[-half:], k[:half + 1]])
        return k / np.linalg.norm(k)

    @staticmethod
    def gaussian_kernel(ell):
        """Unit-norm kernel whose autocorrelation is exp(-k^2 / 2 ell^2)."""
        s = ell / np.sqrt(2.0)
        h = int(np.ceil(4 * s))
        x = np.arange(-h, h + 1)
        k = np.exp(-0.5 * (x / s) ** 2)
        return k / np.linalg.norm(k)

    @staticmethod
    def _colored(rng, n, k):
        return np.convolve(rng.standard_normal(n + len(k) - 1), k, mode='valid')

    @staticmethod
    def _loguniform(rng, lo, hi):
        if hi <= 0 or lo <= 0:
            return 0.0
        if hi == lo:
            return float(lo)
        return float(np.exp(np.log(lo) + rng.random() * (np.log(hi) - np.log(lo))))

    def apply(self, y: np.ndarray, index: int, return_params: bool = False):
        if not self.enabled:
            return (y, 0.0, 0.0) if return_params else y
        # Deterministic for val/test so the metric is comparable epoch to
        # epoch; fresh every call for train so it acts as augmentation.
        rng = (np.random.default_rng(self.seed * 1_000_003 + index)
               if self.deterministic else np.random.default_rng())

        out = np.clip(y.astype(np.float64), 0.0, None)
        C = self._loguniform(rng, self.counts_lo, self.counts_hi)
        sig = self._loguniform(rng, self.gauss_lo, self.gauss_hi)

        kern = self.kernel
        if kern is None and self.corr_len is not None:
            ell = self.corr_len[0] + rng.random() * (self.corr_len[1] - self.corr_len[0])
            kern = self.gaussian_kernel(ell) if ell >= 0.3 else None

        if kern is not None:                            # correlated (real-data-like)
            sd = np.sqrt((out / C if C > 0 else 0.0) + sig ** 2)
            out = out + sd * self._colored(rng, len(out), kern)
        else:
            # 1. Poisson (counting statistics). Scale to a peak count level,
            #    sample, scale back deterministically -- NOT by the noisy max.
            if C > 0:
                out = rng.poisson(out * C).astype(np.float64) / C
            # 2. Gaussian (detector / integration), on the max-normalised scale.
            if sig > 0:
                out = out + rng.normal(0.0, sig, size=out.shape)

        # Max-only renormalisation (see docstring: NOT min-max).
        m = out.max()
        if m <= 0:
            out, m = y.astype(np.float64), 1.0
        res = (out / m).astype(np.float32)
        # the noise parameters in units of the renormalised pattern
        return (res, C * m, sig / m) if return_params else res


class XRDDataset(Dataset):
    def __init__(self, X, SC_t, SX, WL_n, WL_raw, idx, noise: NoiseConfig | None = None):
        self.X = X
        self.SC_t = SC_t          # transformed + standardised scalars
        self.SX = SX              # simplex targets (sum to 1)
        self.WL_n = WL_n          # standardised wavelength (conditioning)
        self.WL_raw = WL_raw      # PHYSICAL wavelength (Angstrom) -- the
                                  # decoder needs the real value per sample,
                                  # not the standardised one
        self.idx = idx
        self.noise = noise or NoiseConfig(enabled=False)

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, i):
        j = self.idx[i]
        xj, C, sig = self.noise.apply(self.X[j], int(j), return_params=True)
        item = {
            'x': torch.from_numpy(np.ascontiguousarray(xj)).unsqueeze(0),  # (1, n_2theta)
            'noise_C': torch.tensor(C, dtype=torch.float64),        # 0: noise-free
            'noise_sigma': torch.tensor(sig, dtype=torch.float64),
            'y_scalar': torch.from_numpy(self.SC_t[j]).float(),
            'y_simplex': torch.from_numpy(self.SX[j]).float(),
        }
        if self.WL_n is not None:
            item['cond'] = torch.tensor([self.WL_n[j]], dtype=torch.float32)
        item['wavelength'] = torch.tensor(self.WL_raw[j], dtype=torch.float32)
        return item


class XRDDataModule(L.LightningDataModule):
    def __init__(self, cache_path: str | Path, batch_size=128, num_workers=8,
                 val_frac=0.1, test_frac=0.1, seed=42,
                 noise=False, noise_counts_lo=1e3, noise_counts_hi=1e6,
                 noise_gauss_lo=0.0, noise_gauss_hi=0.0, noise_corr=None,
                 noise_corr_len=None):
        super().__init__()
        # str, not Path: hparams are pickled into the checkpoint and
        # PyTorch >=2.6's weights_only=True loader rejects pathlib globals.
        cache_path = str(cache_path)
        self.save_hyperparameters()
        self.cache_path = Path(cache_path)

    def setup(self, stage=None):
        d = np.load(self.cache_path, allow_pickle=True)
        X, SC, SX, GROUP, WL = d['X'], d['SC'], d['SX'], d['GROUP'], d['WL']
        if 'tth' not in d.files:
            raise SystemExit(f'{self.cache_path} is an old q-grid cache; rebuild it with '
                             f'xrd_data.py from the 2-theta corpus.')
        self.tth = d['tth'].astype(np.float64)       # the data's 2-theta grid (deg)
        if self.tth.shape != TTH_GRID.shape or np.abs(self.tth - TTH_GRID).max() > 1e-9:
            raise SystemExit('cache 2-theta grid is not TTH_GRID')

        tr, va, te = grouped_split(GROUP, self.hparams.val_frac,
                                   self.hparams.test_frac, self.hparams.seed)

        # Transform (log where specified), then standardise using TRAIN-ONLY
        # statistics -- computing them over the whole set would leak val/test
        # distribution information into the normalisation.
        SC_t = apply_transforms(SC)
        self.mu = SC_t[tr].mean(axis=0)
        self.sd = SC_t[tr].std(axis=0)
        self.sd[self.sd < 1e-12] = 1.0            # guard constant targets
        SC_n = ((SC_t - self.mu) / self.sd).astype(np.float32)

        WL_n = None
        if WAVELENGTH_ROLE == 'input':
            wmu, wsd = WL[tr].mean(), WL[tr].std()
            wsd = wsd if wsd > 1e-12 else 1.0
            WL_n = ((WL - wmu) / wsd).astype(np.float32)
            self.wl_stats = (float(wmu), float(wsd))

        self.n_q = X.shape[1]          # number of 2-theta points (name kept)
        self.cond_dim = 1 if WL_n is not None else 0
        if WAVELENGTH_ROLE == 'fixed' and len(np.unique(np.round(WL, 8))) > 1:
            raise SystemExit(f'WAVELENGTH_ROLE is fixed but the cache has several '
                             f'wavelengths: {np.unique(np.round(WL, 8))}')

        WL_raw = WL.astype(np.float32)
        h = self.hparams
        # Train: fresh noise each epoch (augmentation).
        # Val/test: deterministic per index, so the metric is comparable
        # across epochs instead of jittering with the noise draw.
        corr = list(h.noise_corr) if h.get('noise_corr') else None
        clen = tuple(h.noise_corr_len) if h.get('noise_corr_len') else None
        n_tr = NoiseConfig(h.noise, h.noise_counts_lo, h.noise_counts_hi,
                           h.noise_gauss_lo, h.noise_gauss_hi,
                           deterministic=False, corr=corr, corr_len=clen)
        n_ev = NoiseConfig(h.noise, h.noise_counts_lo, h.noise_counts_hi,
                           h.noise_gauss_lo, h.noise_gauss_hi,
                           deterministic=True, seed=h.seed, corr=corr, corr_len=clen)
        self.ds_tr = XRDDataset(X, SC_n, SX.astype(np.float32), WL_n, WL_raw, tr, n_tr)
        self.ds_va = XRDDataset(X, SC_n, SX.astype(np.float32), WL_n, WL_raw, va, n_ev)
        self.ds_te = XRDDataset(X, SC_n, SX.astype(np.float32), WL_n, WL_raw, te, n_ev)
        if h.noise:
            print(f'noise: Poisson, peak counts log-uniform '
                  f'[{h.noise_counts_lo:g}, {h.noise_counts_hi:g}] '
                  f'(peak SNR ~{h.noise_counts_lo**0.5:.0f}-{h.noise_counts_hi**0.5:.0f})'
                  + (f'; Gaussian sigma log-uniform '
                     f'[{h.noise_gauss_lo:g}, {h.noise_gauss_hi:g}]'
                     if h.noise_gauss_hi > 0 else '; no Gaussian component')
                  + (f'; correlation length uniform {tuple(h.noise_corr_len)} bins'
                     if h.get('noise_corr_len') else '')
                  + (f'; fixed correlation {list(h.noise_corr)}' if h.get('noise_corr') else ''))

        # Leakage assertion: no group may appear in more than one split.
        g_tr, g_va, g_te = set(GROUP[tr]), set(GROUP[va]), set(GROUP[te])
        assert not (g_tr & g_va), 'group leak train/val'
        assert not (g_tr & g_te), 'group leak train/test'
        assert not (g_va & g_te), 'group leak val/test'

        print(f'split: train={len(tr)} val={len(va)} test={len(te)} '
              f'(groups {len(g_tr)}/{len(g_va)}/{len(g_te)}, no overlap)')

    def _dl(self, ds, shuffle):
        return DataLoader(ds, batch_size=self.hparams.batch_size,
                          shuffle=shuffle, num_workers=self.hparams.num_workers,
                          pin_memory=True, drop_last=shuffle,
                          persistent_workers=self.hparams.num_workers > 0)

    def train_dataloader(self):
        return self._dl(self.ds_tr, True)

    def val_dataloader(self):
        return self._dl(self.ds_va, False)

    def test_dataloader(self):
        return self._dl(self.ds_te, False)


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser()
    import paths
    ap.add_argument('--patterns-dir', default=paths.PATTERNS, type=Path)
    ap.add_argument('--kg-dir', default=paths.KG, type=Path)
    ap.add_argument('--cache', default=paths.CACHE, type=Path)
    ap.add_argument('--n-expect', type=int, default=None)
    ap.add_argument('--no-compress', action='store_true',
                    help='skip zlib on the cache (faster write, ~2x disk)')
    a = ap.parse_args()
    build_cache(a.patterns_dir, a.kg_dir, a.cache, a.n_expect,
                compress=not a.no_compress)