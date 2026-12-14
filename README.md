# Automated Diffractometry Through Neuro–Symbolic Synergy

Official implementation for **"Automated Diffractometry Through Neuro–Symbolic Synergy"** by Redad Mehdi, Matthew A. Willard, Roger H. French, Frank Ernst, and Ozan Dernek (Department of Materials Science and Engineering, Case Western Reserve University).

## Overview

This repository couples a position-preserving 1D ConvNeXt neural encoder with a fixed, differentiable symbolic decoder that transcribes the constant-wavelength transmission (`Type:PXC`) powder-diffraction equations of **GSAS-II** into PyTorch at double/single floating-point precision, grounded in an explicit causal powder-diffraction ontology (`ontology/xrd-sim.ttl`).

- **Unified $2\theta$ Grid (`TTH_GRID`)**: Simulation, experimental azimuthal integration, neural encoding, and symbolic profile synthesis share one unresampled 2,000-bin grid over $3.0^\circ \le 2\theta \le 13.0^\circ$ ($0.005^\circ$ step; $\lambda = 18.39\text{ pm}$, $67.42\text{ keV}$).
- **Physically Fixed Latent Space (`27` scalars + `3` phase scale fractions)**: The encoder maps each normalized 2,000-point diffractogram (using 16 regional $2\theta$ tokens) directly to lattice parameters, Lorentzian crystallite sizes, Gaussian microstrains, isotropic Debye–Waller parameters, cylindrical spherical-harmonic texture coefficients, zero shift, and phase fractions for three coexisting phases: hexagonal $\alpha\text{-Ti64}$, body-centered cubic $\beta\text{-Ti64}$, and face-centered cubic $\gamma\text{-(Fe–18Cr–12Ni)}$ (specimen container).
- **Closed-Form Linear Scale & Background + Zero-Label Adaptation**: Overall scale (or decoupled non-negative three-phase scales with Schwarz Bayesian information criterion phase verification) and the 7-term Chebyshev background are solved in closed form by weighted least squares ($w_i = 1/\sigma_i^2$), enabling sim-to-real misfit decomposition (physics gap vs. parameter gap), label-free adaptation on experimental diffractograms via $R_{\text{wp}}$ alone, native $0.16\text{ s}$ ($6.25\text{ Hz}$) transient analysis, and $5\times$ faster Rietveld initialization.

---

## Repository Layout

All project paths are managed centrally in `src/paths.py` relative to the repository root, with optional environment-variable overrides (`XRD_ROOT`, `XRD_RAW_DATA`, `XRD_LABELS`, `XRD_CORPUS`, `XRD_DATA_DIR`, `GSAS2_ENV`).

```text
.
├── README.md                              # Overview, setup, workflow, and figure/table reproduction map
├── LICENSE                                # MIT License
├── .gitignore                             # Ignore rules for generated data, checkpoints, and outputs
├── requirements.txt                       # Core PyTorch/scientific dependencies + optional extras
├── ontology/
│   └── xrd-sim.ttl                        # Causal powder-diffraction OWL/RDF ontology (v0.5.0)
├── data/
│   └── reference/                         # Fixed crystallographic & calibration inputs:
│       ├── alphap.cif                     #   alpha-Ti64 structure model (P6_3/mmc)
│       ├── beta.cif                       #   beta-Ti64 structure model (Im-3m)
│       ├── steel.cif                      #   gamma-(Fe-18Cr-12Ni) container structure model (Fm-3m)
│       ├── instrument_ceo2_pyfai.instprm  #   CeO2 SRM 674b instrument profile on TTH_GRID (Type:PXC)
│       ├── instrument_prm_081723.instprm  #   Reference refinement instrument profile for matched evaluation
│       ├── det0.poni                      #   pyFAI planar GE 41RT detector geometry (L = 972.8 mm)
│       ├── mask.edf                       #   Beamstop & dead-pixel mask (2048 x 2048)
│       ├── background_ranges_2theta.json  #   7-term Chebyshev background prior bounds
│       └── noise_model_2theta.json        #   Empirical consecutive-frame noise verification summary
├── src/
│   ├── paths.py                           #   Portable path registry & directory initializer
│   ├── xrd_targets.py                     #   2,000-bin TTH_GRID & 27+3 parameter specification
│   ├── phase_fraction_conversion.py       #   Exact GSAS-II scale <-> mass/mole fraction conversion
│   ├── symbolic_xrd_decoder.py            #   Differentiable PyTorch transcription of GSAS-II powder physics
│   ├── xrd_decoder_model.py               #   Three-phase Ti-6Al-4V / steel decoder builder & presets
│   ├── xrd_forward.py                     #   Batched 2-theta forward layer, weights, and R_wp
│   ├── bkg_fit.py                         #   Closed-form WLS scale + 7-term Chebyshev solver
│   ├── ti64_sampling_prior.py             #   Label-free physical prior & LHS sampler (Table 1)
│   ├── g2_simulation.py                   #   GSAS-II scriptable 1D powder histogram wrapper
│   ├── simulate.py                        #   50,000-diffractogram + causal JSON-LD KG generator
│   ├── integrate_real.py                  #   2D .ge2/.tif dark-subtraction & pyFAI azimuthal integration
│   ├── measure_real_noise.py              #   Consecutive-frame Poisson/Gaussian/correlation noise audit
│   ├── xrd_data.py                        #   Corpus cache builder (cache.npz) & Lightning DataModule
│   ├── xrd_model.py                       #   16-segment 1D ConvNeXt encoder + physics training module
│   ├── train.py                           #   Config-driven pretraining (with and without symbolic decoder)
│   ├── predict_real.py                    #   Batched encoder + symbolic-decoder inference on real data
│   ├── compare_with_rietveld.py           #   Matched evaluation against reference Rietveld refinements
│   ├── rescore_table.py                   #   Table 3 paired decoder ablation & cluster-bootstrap CIs
│   ├── adapt_vw.py                        #   600-step label-free experimental adaptation via R_wp
│   ├── ablation_background.py             #   Supplementary Table 1 background-solving ablation
│   ├── init_test.py                       #   Gradient Rietveld initialization benchmark (encoder vs. CIF)
│   ├── analyze_beyond_reference.py        #   0.16 s (6.25 Hz) single-frame, rapid-quench & 3-cycle analysis
│   ├── make_figures.py                    #   Generator for Figs. 2, 4–7, 10, and Supp. Fig. 1
│   ├── fig_detector_geometry.py           #   Generator for Fig. 3 (planar detector geometry & solid angle)
│   └── fig_beyond_reference.py            #   Generator for Figs. 8 & 9 (0.16 s quench & 3-cycle CCT)
└── checks/
    ├── check_rwp48.py                     #   Decoder vs. GSAS-II R_wp equivalence on synthetic corpus
    ├── check_sim_vs_decoder.py            #   Pointwise profile equivalence (decoder vs. GSAS-II)
    ├── check_kg_ontology.py               #   JSON-LD causal KG validation against ontology/xrd-sim.ttl
    ├── check_bkg_prior.py                 #   7-term Chebyshev background prior coverage check
    └── dec_vs_gsas2_refined.py            #   Table 1 reflection-by-reflection validation (187,800 reflections)
```

---

## Installation

1. **Clone the repository and install core dependencies** (Python 3.10–3.12; sufficient for the differentiable Rietveld decoder, neural encoder, pretraining, adaptation, evaluation, and plotting):
   ```bash
   git clone https://github.com/cwru-sdle/neurosymbolic-pxrd.git
   cd neurosymbolic-pxrd
   python -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```
   *(Install a CUDA-enabled build of `torch` matching your GPU driver from [pytorch.org](https://pytorch.org) for GPU training and fast batched evaluation.)*

2. **Optional packages for specific upstream steps**:
   - **2D detector azimuthal integration & Fig. 3 raw-detector panel** (`src/integrate_real.py`, `src/fig_detector_geometry.py`):
     ```bash
     pip install "pyFAI>=2024.2" "fabio>=2024.4"
     ```
   - **Causal KG RDF/OWL schema validation** (`checks/check_kg_ontology.py`):
     ```bash
     pip install "rdflib>=7.0"
     ```
   - **Synthetic corpus simulation from scratch** (`src/simulate.py`, `src/g2_simulation.py`): install **GSAS-II** (`gsas2full` via `conda-forge`) and optionally set `GSAS2_ENV=/path/to/GSAS-II` if GSAS-II is not installed as a standard site-package. Note that `src/symbolic_xrd_decoder.py` is pure PyTorch and does **not** require GSAS-II.

---

## Quickstart (Out-of-the-Box Verification Without External Data)

Verify the directory layout, bundled CIF/instrument reference files, self-tests, and pure-PyTorch symbolic decoder immediately after cloning:

```bash
# 1. Verify bundled reference inputs and initialize working folders
python src/paths.py --init

# 2. Sample 20,000 parameter draws from the label-free physical prior & verify SH pole-density bounds (Table 1)
python src/ti64_sampling_prior.py

# 3. Render the workflow overview schematic (Fig. 2)
python src/make_figures.py --only graphical_abstract

# 4. Synthesize a three-phase diffractogram & backpropagate through the differentiable GSAS-II decoder
python -c "
import sys; sys.path.insert(0, 'src')
import torch
from xrd_decoder_model import build_ti64_decoder_2theta
dec = build_ti64_decoder_2theta()
t = lambda v, rg=False: torch.tensor(v, dtype=torch.float64, requires_grad=rg)
lat = {
    'steel__lat_a': t(3.640), 'steel__crystallite_size': t(5000.0),
    'steel__microstrain': t(0.010), 'steel__b_iso': t(1.2),
    'steel__C(4,1)': t(0.0), 'steel__C(6,1)': t(0.0), 'steel__C(8,1)': t(0.0),
    'alpha__lat_a': t(2.945, rg=True), 'alpha__lat_c': t(4.710),
    'alpha__crystallite_size': t(4000.0), 'alpha__microstrain': t(0.010),
    'alpha__b_iso': t(1.5), 'alpha__C(2,0)': t(0.0), 'alpha__C(4,0)': t(0.0),
    'beta__lat_a': t(3.280), 'beta__crystallite_size': t(6000.0),
    'beta__microstrain': t(0.010), 'beta__b_iso': t(1.8), 'beta__C(4,1)': t(0.0),
    'zero_shift': t(0.0), 'phase_fractions': t([0.15, 0.55, 0.30]),
}
out = dec(lat)
out['peaks_only'].sum().backward()
print('Grid:', tuple(dec.two_theta_grid.shape),
      'Profile max:', round(float(out['peaks_only'].max()), 2),
      'd(sum)/d(alpha_a):', round(float(lat['alpha__lat_a'].grad), 2))
"
```

---

## End-to-End Reproduction Workflow

```bash
# 1. Azimuthally integrate raw 2D beamline images onto the 2,000-bin TTH_GRID (optional if NPZ provided)
#    Set XRD_RAW_DATA=/path/to/raw_runs and XRD_LABELS=/path/to/reference_csvs
python src/integrate_real.py --workers 16

# 2. Simulate the 50,000-diffractogram training corpus + causal JSON-LD KGs & build training cache
python src/simulate.py 0 50000
python src/xrd_data.py

# 3. Pretrain the neuro-symbolic model (edit CONFIG['recon_weight']=0.0 in src/train.py for decoder-free ablation)
python src/train.py

# 4. Evaluate simulation-trained encoder on experimental data & decompose sim-to-real misfit
python src/predict_real.py <path/to/checkpoint.ckpt>
python src/compare_with_rietveld.py
python src/rescore_table.py

# 5. Run 600-step label-free adaptation on unlabeled AM diffractograms (wrought runs strictly held out)
python src/adapt_vw.py <path/to/checkpoint.ckpt> --fix rietveld --arms pure
python src/compare_with_rietveld.py \
    --predictions results/adapt_vw/adapt_vw_fixrietveld_predictions_per_frame.csv \
    --name adapted_encoder

# 6. Run Supplementary Table 1 background ablation & Rietveld initialization benchmark
python src/ablation_background.py
python src/init_test.py

# 7. Evaluate 0.16 s (6.25 Hz) single-frame benchmark, rapid-quench burst, and unrefined 3-cycle study
python src/analyze_beyond_reference.py

# 8. Run symbolic-decoder, prior/noise self-test, & ontology verification checks
python src/measure_real_noise.py --selftest
python checks/check_bkg_prior.py --selftest
python checks/check_rwp48.py
python checks/check_sim_vs_decoder.py
python checks/check_kg_ontology.py
python checks/dec_vs_gsas2_refined.py --skip-gsas2

# 9. Render all publication figures (PDF/PNG/SVG + source_data CSVs in results/figures/)
python src/make_figures.py
python src/fig_beyond_reference.py
python src/fig_detector_geometry.py --tif <path/to/2d_frame.tif>
```

---

## Reproducing Paper Figures & Tables

| Paper Item | Description | Script & Command | Primary Output |
| :--- | :--- | :--- | :--- |
| **Fig. 1** | Conceptual schematic of synchrotron transmission diffraction cones & rings | Illustrative schematic (not data-generated) | — |
| **Fig. 2** | Overview of the 4-stage neuro-symbolic approach | `python src/make_figures.py --only graphical_abstract` | `results/figures/graphical_abstract.pdf` |
| **Fig. 3** | Planar 2D detector transmission geometry, $2\theta$ ring cutoffs & pixel solid angle $\Delta\Omega$ | `python src/fig_detector_geometry.py --tif <frame.tif>` | `results/figures/fig_detector_geometry.pdf` |
| **Fig. 4** | 1D ConvNeXt encoder (16 $2\theta$ segments) + differentiable GSAS-II symbolic decoder | `python src/make_figures.py --only fig1_architecture` | `results/figures/fig1_architecture.pdf` |
| **Fig. 5** | Sim-to-real misfit decomposition (physics gap vs. parameter gap) & parameter errors | `python src/make_figures.py --only fig2_decomposition` | `results/figures/fig3_decomposition.pdf` |
| **Fig. 6** | Experimental diffractogram fits before & after label-free adaptation (AM & unseen wrought) | `python src/make_figures.py --only fig6_fits` | `results/figures/fig6_fits.pdf` |
| **Fig. 7** | Full thermal-cycle trajectories ($T$, lattice constants, phase fraction) on adapted AM vs. unseen wrought | `python src/make_figures.py --only fig4b_trajectories` | `results/figures/fig4_trajectories.pdf` |
| **Fig. 8** | Sub-second ($0.16\text{ s}$, $6.25\text{ Hz}$) rapid-quench burst analysis ($T_{\text{s}}$, early $f_\alpha$, two-stage $W_{\text{V}}^\beta$) | `python src/fig_beyond_reference.py --only v14` | `results/figures/fig_v14_quench.pdf` |
| **Fig. 9** | Zero-label analysis & CCT diagram of unrefined 3-cycle $\beta$-solutionizing study ($1{,}510$ patterns) | `python src/fig_beyond_reference.py --only v32` | `results/figures/fig_v32_cycles.pdf` |
| **Fig. 10** | Rietveld initialization convergence from simulation-trained encoder vs. CIF starts ($776$ patterns) | `python src/make_figures.py --only fig5_refinement_starts` | `results/figures/fig5_refinement.pdf` |
| **Supp. Fig. 1** | Held-out simulated test-set $R_{\text{wp}}$ distribution & representative profile fit | `python src/make_figures.py --only fig_test_fit` | `results/figures/fig2_test_fit.pdf` |
| **Table 1** | Reflection-by-reflection comparison between symbolic decoder and GSAS-II ($187{,}800$ reflections) | `python checks/dec_vs_gsas2_refined.py --skip-gsas2` | `results/decoder_vs_gsas2/summary.txt` |
| **Table 2** | Effect of coupling the symbolic decoder during training (cluster-bootstrap 95% CIs) | `python src/rescore_table.py` | Formatted table (`stdout`) |
| **Supp. Table 1** | Label-free physical sampling prior for the $50{,}000$-diffractogram simulated corpus | `src/ti64_sampling_prior.py` (`src/measure_real_noise.py`, `checks/check_bkg_prior.py`) | `corpus/prior_spec.json` |
| **Supp. Table 2** | Closed-form WLS scale + 7-term Chebyshev background vs. encoder-predicted background | `python src/ablation_background.py` | `results/ablation_background/{summary.txt,si_table.tex}` |

---

## Data Availability

- Fixed crystallographic structure models (`*.cif`), instrument profiles (`*.instprm`), planar detector calibration (`det0.poni`, `mask.edf`), causal diffraction ontology (`ontology/xrd-sim.ttl`), and background/noise prior specifications are bundled directly in `data/reference/` and `ontology/`.
- The 50,000-diffractogram synthetic training corpus and accompanying causal knowledge graphs are reproducible via `src/simulate.py` and will be archived publicly upon publication.
- The in-situ high-energy synchrotron X-ray diffraction dataset of $\text{Ti–6Al–4V}$ was recorded at CHESS beamline FAST by Whitney *et al.*, *Metall. Mater. Trans. A* **56**, 241–257 (2025) ([doi:10.1007/s11661-024-07630-2](https://doi.org/10.1007/s11661-024-07630-2)), and is available from the corresponding authors upon reasonable request.

---

## Citation

```bibtex
@article{mehdi2026neurosymbolic,
  title   = {Automated Diffractometry Through Neuro--Symbolic Synergy},
  author  = {Mehdi, Redad and Willard, Matthew A. and French, Roger H. and Ernst, Frank and Dernek, Ozan},
  year    = {2026}
}
```

## License

Released under the [MIT License](LICENSE).
