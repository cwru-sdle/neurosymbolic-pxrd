#!/usr/bin/env python3
"""
train.py -- the encoder, trained on the simulated corpus with the
supervised latent loss plus the physics reconstruction loss (exact-GSAS-II decoder).

Edit CONFIG below, then:

    python train.py

No command-line arguments. Every setting lives in the CONFIG block so a run
is fully described by the file itself -- which also means the exact
configuration is reproducible from version control rather than from shell
history.

Prerequisite: the cache built by xrd_data.py from the 2-theta corpus
(simulate.py):

    python xrd_data.py        # defaults: corpus/{patterns,kg} -> corpus/cache.npz

The encoder input is the 2000-point pattern on TTH_GRID (no stride, no
resampling); the decoder in the physics loss evaluates on the same points.
"""

from __future__ import annotations

from pathlib import Path
from types import NoneType

import paths

# Configuration -- edit this block, then run `python train.py`
CONFIG = dict(

    # data
    cache=str(paths.CACHE),               # corpus/cache.npz
    batch_size=256,
    num_workers=16,
    val_frac=0.10,
    test_frac=0.10,
    seed=42,

    # noise augmentation: bounds follow from detector geometry and pyFAI
    # integration (checked a posteriori by measure_real_noise.py):
    #   counts C: ~7e2-3e3 pixels/bin x 50-16383 counts x 1-10 frames -> 1e5-1e8
    #   sigma_g : residual readout/dark floor after integration -> 1e-6-1e-3
    #   corr_len: pixel splitting (~2.4 bins) + detector PSF -> 0-5 bins
    noise=True,
    noise_counts_lo=1e5,
    noise_counts_hi=1e8,
    noise_gauss_lo=1e-6,
    noise_gauss_hi=1e-3,
    noise_corr_len=(0.0, 5.0),
    noise_corr=[],            # fixed rho_1..rho_K instead (tests only)

    # model ('tiny' ~1.9M | 'small' ~28M | 'base' ~54.4M params)
    size='base',
    pool_tokens=16,           # 16 ordered 2-theta segments (0 = global pool)
    drop_path=0.1,

    # optimisation
    lr=5e-5,
    weight_decay=0.05,
    max_epochs=500,
    warmup_epochs=5,
    simplex_weight=1.0,
    latent_weights=False,     # False = uniform weight across scalar targets

    # physics reconstruction loss (ramped in after recon_warmup_epochs;
    # set recon_weight=0.0 and run_name='xrd_encoder_only_2theta' for Table 3 ablation)
    recon_weight=0.5,
    recon_warmup_epochs=1,
    recon_subset=256,         # samples per batch evaluated through the decoder

    # fallback R_wp noise weights when noise=False (also stored in hparams)
    rwp_counts=3e6,
    rwp_sigma_gauss=1e-4,

    # hardware (decoder always runs in float64; avoid fp16 '16-mixed' GradScaler)
    devices="auto",
    precision='32-true',
    gradient_clip_val=1.0,

    # output
    out_dir=str(paths.RUNS),              # runs/<run_name>/version_N/
    run_name='xrd_encoder_decoder_2theta',
    early_stopping_patience=15,
    save_top_k=3,

    # resume: None (from scratch), a .ckpt path, or 'last'
    resume=None,
)

import torch

try:
    import lightning as L
    from lightning.pytorch.callbacks import (
        EarlyStopping,
        LearningRateMonitor,
        ModelCheckpoint,
    )
    from lightning.pytorch.loggers import CSVLogger, TensorBoardLogger
except ImportError:                                  # pragma: no cover
    import pytorch_lightning as L  # type: ignore
    from pytorch_lightning.callbacks import (
        EarlyStopping,
        LearningRateMonitor,
        ModelCheckpoint,
    )
    from pytorch_lightning.loggers import CSVLogger

from xrd_data import XRDDataModule
from xrd_model import LitXRDEncoder

SIZES = {
    'tiny':  ((2, 2, 4, 2), (32, 64, 128, 256)),
    'small': ((3, 3, 9, 3), (64, 128, 256, 512)),
    'base':  ((3, 3, 27, 3), (96, 192, 384, 768)),
}


def main(cfg: dict = CONFIG):
    L.seed_everything(cfg['seed'], workers=True)

    if cfg['size'] not in SIZES:
        raise SystemExit(f"size must be one of {list(SIZES)}")
    depths, dims = SIZES[cfg['size']]

    cache = Path(cfg['cache'])
    if not cache.exists():
        raise SystemExit(
            f"cache not found: {cache}\n"
            f"Build it first:\n"
            f"  python xrd_data.py --cache {cache}"
        )

    dm = XRDDataModule(
        cache, batch_size=cfg['batch_size'], num_workers=cfg['num_workers'],
        val_frac=cfg['val_frac'], test_frac=cfg['test_frac'], seed=cfg['seed'],
        noise=cfg['noise'],
        noise_counts_lo=cfg['noise_counts_lo'],
        noise_counts_hi=cfg['noise_counts_hi'],
        noise_gauss_lo=cfg['noise_gauss_lo'],
        noise_gauss_hi=cfg['noise_gauss_hi'],
        noise_corr=cfg.get('noise_corr') or None,
        noise_corr_len=cfg.get('noise_corr_len') or None,
    )
    dm.setup()

    print(f"\nmodel: {cfg['size']}  2-theta points: {dm.n_q}  "
          f"cond dim: {dm.cond_dim}")
    if cfg['recon_weight'] > 0:
        print(f"physics loss ON: weight {cfg['recon_weight']}, "
              f"warmup {cfg['recon_warmup_epochs']} ep, "
              f"subset {cfg['recon_subset']}/{cfg['batch_size']}, "
              f"decoder on the data grid ({dm.n_q} points)")
    else:
        print("physics loss OFF (supervised only) -- forward model not built")

    model = LitXRDEncoder(
        n_q=dm.n_q, cond_dim=dm.cond_dim,
        lr=cfg['lr'], weight_decay=cfg['weight_decay'],
        simplex_weight=cfg['simplex_weight'],
        depths=depths, dims=dims, drop_path_rate=cfg['drop_path'],
        warmup_epochs=cfg['warmup_epochs'], max_epochs=cfg['max_epochs'],
        recon_weight=cfg['recon_weight'],
        recon_warmup_epochs=cfg['recon_warmup_epochs'],
        recon_subset=cfg['recon_subset'],
        tth_grid=dm.tth,
        rwp_counts=cfg['rwp_counts'],
        rwp_sigma_gauss=cfg['rwp_sigma_gauss'],
        scalar_mu=dm.mu, scalar_sd=dm.sd,
        latent_weights=cfg['latent_weights'],
        pool_tokens=cfg.get('pool_tokens', 16),
        )

    devices = cfg['devices']
    multi = isinstance(devices, int) and devices > 1

    # one folder per run: runs/<run_name>/version_N/ holds the CSV metrics, the
    # TensorBoard events and checkpoints/ (both loggers share the version)
    csv_logger = CSVLogger(cfg['out_dir'], name=cfg['run_name'])
    loggers = [csv_logger, TensorBoardLogger(cfg['out_dir'], name=cfg['run_name'],
                                             version=csv_logger.version)]

    precision = cfg['precision']
    if precision.startswith('bf16') and not (torch.cuda.is_available()
                                             and torch.cuda.is_bf16_supported()):
        print(f"precision: {precision} not supported here -> '32-true'")
        precision = '32-true'
    if precision.startswith('16'):
        print("WARNING: fp16 mixed precision uses a GradScaler that skips "
              "overflowing steps silently; watch train/amp_scale and "
              "train/skipped_steps.")
    print(f'precision: {precision}')

    trainer = L.Trainer(
        max_epochs=cfg['max_epochs'],
        accelerator='auto',
        devices=devices,
        strategy='ddp' if multi else 'auto',
        precision=precision,
        gradient_clip_val=cfg['gradient_clip_val'],
        logger=loggers,
        callbacks=[
            ModelCheckpoint(monitor='val/loss_sup', mode='min',
                            save_top_k=cfg['save_top_k'],
                            filename='{epoch}-{val/loss_sup:.5f}',
                            auto_insert_metric_name=False,
                            save_last=True),       # last.ckpt: exact resume point
            EarlyStopping(monitor='val/loss_sup', mode='min',
                          patience=cfg['early_stopping_patience']),
            LearningRateMonitor(logging_interval='epoch'),
        ],
        log_every_n_steps=25,
        deterministic=False,
    )

    # Record the exact config next to the metrics, so a run is
    # self-documenting rather than depending on the file's current state.
    log_dir = Path(trainer.logger.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    import json
    with open(log_dir / 'config.json', 'w') as f:
        json.dump({k: (str(v) if isinstance(v, Path) else v)
                   for k, v in cfg.items()}, f, indent=2)

    ckpt = cfg.get('resume')
    if ckpt == 'last':
        run = Path(cfg['out_dir']) / cfg['run_name']
        lasts = sorted(run.glob('version_*/checkpoints/last*.ckpt'),
                       key=lambda p: p.stat().st_mtime)
        ckpt = lasts[-1] if lasts else paths.latest_checkpoint(cfg['run_name'])
        if ckpt is None:
            raise FileNotFoundError(f'no checkpoint under {run}')
    if ckpt is not None:
        ck = torch.load(ckpt, map_location='cpu', weights_only=False)
        ep = ck.get('epoch', -1)
        es = [v for k, v in ck.get('callbacks', {}).items() if 'EarlyStopping' in k]
        print(f'resuming from {ckpt} (finished epoch {ep}; new logs in {log_dir})')
        if ep + 1 >= cfg['max_epochs']:
            print(f'WARNING: checkpoint is at max_epochs={cfg["max_epochs"]}; nothing to do '
                  f'unless max_epochs is raised (which also restretches the LR cosine).')
        if es and es[0].get('stopped_epoch', 0):
            print(f"WARNING: that run was stopped by early stopping at epoch "
                  f"{es[0]['stopped_epoch']} (no val/loss_sup improvement for "
                  f"{es[0].get('patience')} epochs); resuming will stop again almost at once.")
        del ck

    trainer.fit(model, dm, ckpt_path=str(ckpt) if ckpt is not None else None)
    trainer.test(model, dm, ckpt_path='best')


if __name__ == '__main__':
    main()