#!/usr/bin/env python3
"""
paths.py

File and directory locations for the pipeline. Defaults resolve relative to the
repository root (PROJECT, parent of src/), with optional environment overrides:

    XRD_ROOT      Repository root (default: parent of src/)
    XRD_RAW_DATA  Raw 2D detector runs (.ge2 / .tif) (default: data/raw)
    XRD_LABELS    Reference Rietveld CSVs (*_seq_int1*.csv) (default: data/labels)
    XRD_CORPUS    Simulated corpus and cache.npz (default: corpus)
    XRD_DATA_DIR  Fixed CIF / instprm / PONI / mask inputs (default: data/reference)
    GSAS2_ENV     Optional path to a non-pip GSAS-II installation

Usage:
    python src/paths.py          # print resolved layout and check reference files
    python src/paths.py --init   # create working directories
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

# roots and optional external overrides
PROJECT = Path(os.environ.get('XRD_ROOT', Path(__file__).resolve().parents[1]))
DATA = PROJECT / 'data'

RAW_ROOT = Path(os.environ.get('XRD_RAW_DATA', os.environ.get('XRD_RAW_ROOT', DATA / 'raw')))
LABELS = Path(os.environ.get('XRD_LABELS', DATA / 'labels'))
RAW_LABELS = (
    Path(os.environ['XRD_LABELS'])
    if 'XRD_LABELS' in os.environ
    else (RAW_ROOT / 'Labels--PhaseFractions' if (RAW_ROOT / 'Labels--PhaseFractions').exists() else LABELS)
)
CORPUS_DIR = Path(os.environ.get('XRD_CORPUS', PROJECT / 'corpus'))
GSAS2_ENV = os.environ.get('GSAS2_ENV', '')

# code and ontology
SRC = PROJECT / 'src'
ONTOLOGY = PROJECT / 'ontology' / 'xrd-sim.ttl'

# reference crystallographic and calibration inputs
REFERENCE = Path(os.environ.get('XRD_DATA_DIR', DATA / 'reference'))
CIF = {
    'steel': REFERENCE / 'steel.cif',
    'alpha': REFERENCE / 'alphap.cif',
    'beta': REFERENCE / 'beta.cif',
}
INSTPRM = REFERENCE / 'instrument_ceo2_pyfai.instprm'
INSTPRM_REF = REFERENCE / 'instrument_prm_081723.instprm'
PONI = REFERENCE / 'det0.poni'
MASK = REFERENCE / 'mask.edf'

# integrated experimental diffractograms
REAL = DATA / 'real'
REAL_NPZ = REAL / 'real_patterns_2theta.npz'
REAL_META = REAL / 'real_meta_2theta.csv'

# simulated corpus
PATTERNS = CORPUS_DIR / 'patterns'
KG = CORPUS_DIR / 'kg'
CACHE = CORPUS_DIR / 'cache.npz'

# training checkpoints and evaluation results
RUNS = PROJECT / 'runs'
RESULTS = PROJECT / 'results'
PREDICT = RESULTS / 'predict'
PREDICT_DECODER = PREDICT / 'decoder'
PREDICT_ENCODER_ONLY = PREDICT / 'encoder_only'
REAL_LATENTS = PREDICT_DECODER / 'real_latents_2theta.csv'
REAL_RECON = PREDICT_DECODER / 'real_recon_2theta.npz'
REAL_LATENTS_ENCODER_ONLY = PREDICT_ENCODER_ONLY / 'real_latents_2theta.csv'
REAL_RECON_ENCODER_ONLY = PREDICT_ENCODER_ONLY / 'real_recon_2theta.npz'

ADAPT_VW = RESULTS / 'adapt_vw'
ADAPTED_PREDICTIONS = ADAPT_VW / 'adapt_vw_fixrietveld_predictions_per_frame.csv'

COMPARISON = RESULTS / 'comparison_with_rietveld'
COMPARISON_SIM = COMPARISON / 'simulation_trained_encoder' / 'per_frame.csv'
COMPARISON_ADAPTED = COMPARISON / 'adapted_encoder' / 'per_frame.csv'

BEYOND_REF = RESULTS / 'beyond_reference'

DIRS = [
    SRC, ONTOLOGY.parent, REFERENCE, LABELS, REAL, PATTERNS, KG, RUNS,
    PREDICT, PREDICT_DECODER, PREDICT_ENCODER_ONLY, ADAPT_VW, COMPARISON, BEYOND_REF,
]
REQUIRED_INPUTS = [*CIF.values(), INSTPRM, INSTPRM_REF, PONI, MASK, ONTOLOGY]


def ensure(*dirs: Path) -> None:
    for d in dirs:
        Path(d).mkdir(parents=True, exist_ok=True)


def latest_checkpoint(run_name: str) -> Path | None:
    """Return newest checkpoint under runs/<run_name>/version_*/checkpoints/*.ckpt."""
    c = sorted((RUNS / run_name).glob('version_*/checkpoints/*.ckpt'), key=lambda p: p.stat().st_mtime)
    return c[-1] if c else None


if __name__ == '__main__':
    if '--init' in sys.argv:
        ensure(*DIRS)
    print(f'PROJECT     {PROJECT}')
    print(f'CORPUS_DIR  {CORPUS_DIR}')
    print(f'RAW_ROOT    {RAW_ROOT}')
    print(f'LABELS      {LABELS}\n')
    for d in DIRS:
        rel = d.relative_to(PROJECT) if PROJECT in d.parents else d
        print(f'  {"ok " if d.exists() else "-- "} {rel}/')
    print('\nreference inputs:')
    for f in REQUIRED_INPUTS:
        rel = f.relative_to(PROJECT) if PROJECT in f.parents else f
        print(f'  {"ok " if f.exists() else "MISSING"} {rel}')
