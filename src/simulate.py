"""
Ti-64 / 316L PXRD Simulation with Causal Knowledge Graph Generation.

Simulates three-phase (316L container + alpha + beta Ti-6Al-4V) powder
diffraction patterns with GSAS-II and writes a per-pattern JSON-LD causal
knowledge graph in the xrdsim ontology (ontology/xrd-sim.ttl, v0.5).

DESIGN SPECIFICATION
    * Native 2-theta, no resampling: every pattern is computed by GSAS-II on
      exactly the 2-theta points of the real data (the 2000 pyFAI bin centres
      over 3-13 deg, azimint.json) and saved there. pattern.npy columns:
      (two_theta_deg, intensity / max, background / max).
    * Instrument = CeO2 calibration of the pyFAI integration
      (instrument_ceo2_pyfai.instprm): fixed U V W X Y, SH/L 0.002, Lam 0.1839.
    * Texture = GSAS-II cylindrical spherical harmonics (order 8 steel, 4 alpha,
      4 beta), the reference refinements' model, with positive pole densities
      (ti64_sampling_prior.sample_sh_texture).
    * Crystallite size sampled, Lorentzian (LGmix 1); microstrain Gaussian
      (LGmix 0).
    * Sample displacement is recorded (0: a per-run calibration, not sampled)
      and the axial-divergence (FCJ) asymmetry, polarization, f'/f'' and the
      Debye-Scherrer geometry are written as causes in the KG.
    * Every value in the KG is what GSAS-II used; the decoder
      (xrd_decoder_model.build_ti64_decoder_2theta) reproduces the stored
      pattern from the KG parameters (xrd_targets.extract_from_kg).

Requires: GSAS-II (GSASIIscriptable), numpy, ti64_sampling_prior.py,
phase_fraction_conversion.py, g2_simulation.py
"""

import sys
import os
import json
import contextlib
import tempfile
import numpy as np
from phase_fraction_conversion import scale_to_weight, CELL_MASS
from pathlib import Path
from tqdm import tqdm

import paths

if getattr(paths, 'GSAS2_ENV', ''):
    sys.path.insert(0, str(paths.GSAS2_ENV))

try:
    import GSASIIscriptable as G2sc
except ImportError:                      # GSAS-II >= 2.0 installs as a package
    from GSASII import GSASIIscriptable as G2sc
from g2_simulation import g2_simulation

from ti64_sampling_prior import PRIOR, N_DIMS as PRIOR_N_DIMS, sample_params, sh_terms, _LAUE

with contextlib.redirect_stdout(None):
    G2sc.SetPrintLevel('none')

XRDSIM = "https://cwrusdle.bitbucket.io/xrdsim/"
CCO = "https://www.commoncoreontologies.org/"
G2NS = "https://cwrusdle.bitbucket.io/xrdsim/gsas2#"
KG_VERSION = "0.5"

DATA_DIR = paths.REFERENCE                # data/reference (or $XRD_DATA_DIR)
ALPHA_CIF = str(paths.CIF['alpha'])
BETA_CIF = str(paths.CIF['beta'])
STEEL_CIF = str(paths.CIF['steel'])       # 316L container, FCC Fm-3m
INSTPRM = str(DATA_DIR / PRIOR['instprm'])

# The real data's 2-theta axis: pyFAI integrate1d, unit 2th_deg,
# radial_range (3, 13), npt 2000 -> bin centres 3.0025 + 0.005 i.
TTH_MIN, TTH_MAX, N_TTH = 3.0025, 12.9975, 2000
TTH_GRID = 3.0 + 0.005 * (np.arange(N_TTH) + 0.5)

GONIO_RADIUS_MM = 200.0     # GSAS-II default; only DisplaceX/R, DisplaceY/R matter
N_BKG = 7                   # chebyschev-1 terms (xrd_targets.N_BKG_COEFFS)
PHASE_KEYS = ('steel', 'alpha', 'beta')
SPACE_GROUP = {'steel': 'Fm-3m', 'alpha': 'P6_3/mmc', 'beta': 'Im-3m'}
PHASE_LABEL = {'steel': '316L stainless steel (FCC)', 'alpha': 'alpha-Ti (HCP)', 'beta': 'beta-Ti (BCC)'}

JSONLD_CONTEXT = {
    "xrdsim": XRDSIM,
    "cco": CCO,
    "g2": G2NS,
    "xsd": "http://www.w3.org/2001/XMLSchema#",
    "rdfs": "http://www.w3.org/2000/01/rdf-schema#",
    "@vocab": XRDSIM,
    "hasPhase": {"@id": "xrdsim:hasPhase", "@type": "@id"},
    "belongsToPhase": {"@id": "xrdsim:belongsToPhase", "@type": "@id"},
    "producedFrom": {"@id": "xrdsim:producedFrom", "@type": "@id"},
    "hasReflection": {"@id": "xrdsim:hasReflection", "@container": "@set"},
    "hasPeakDeviation": {"@id": "xrdsim:hasPeakDeviation", "@container": "@set"},
    "hasPatternDeviation": {"@id": "xrdsim:hasPatternDeviation", "@container": "@set"},
    "causedByFeature": {"@id": "xrdsim:causedByFeature", "@type": "@id"},
    "causedByInstrument": {"@id": "xrdsim:causedByInstrument", "@type": "@id"},
    "governedBy": {"@id": "xrdsim:governedBy", "@type": "@id"},
    "qualityOf": {"@id": "xrdsim:qualityOf", "@type": "@id"},
    "hasBackgroundModel": {"@id": "xrdsim:hasBackgroundModel"},
    "hasNoiseContribution": {"@id": "xrdsim:hasNoiseContribution"},
    "hasPhaseFraction": {"@id": "xrdsim:hasPhaseFraction", "@container": "@set"},
    "ofPhase": {"@id": "xrdsim:ofPhase", "@type": "@id"},
}


def read_instprm(path):
    raw = {}
    for line in open(path):
        if ':' in line and not line.lstrip().startswith('#'):
            k, v = line.split(':', 1)
            raw[k.strip()] = v.strip()
    return raw


INST = {k: float(v) for k, v in read_instprm(INSTPRM).items() if k not in ('Type',)}
SHL_EFF = max(INST.get('SH/L', 0.002), 0.002)       # GSAS-II floors SH/L at 0.002


def latin_hypercube_sample(n_samples, n_dims, seed=42):
    """Generate Latin Hypercube samples in [0, 1]^n_dims."""
    rng = np.random.default_rng(seed)
    samples = np.zeros((n_samples, n_dims))
    for d in range(n_dims):
        perm = rng.permutation(n_samples)
        samples[:, d] = (perm + rng.random(n_samples)) / n_samples
    return samples


def _r(x, n=7):
    """Round to n significant digits (keeps the KG compact)."""
    x = float(x)
    return 0.0 if x == 0.0 else float(f'{x:.{n}g}')


def polarization(pola, tth_deg, azm_deg=0.0):
    """GSASIIpwd.Polarization."""
    ca, sa = np.cos(np.radians(azm_deg)) ** 2, np.sin(np.radians(azm_deg)) ** 2
    return ((1 - pola) * ca + pola * sa) * np.cos(np.radians(tth_deg)) ** 2 + (1 - pola) * sa + pola * ca


def fcj_offset_deg(pos_deg, shl):
    """Centre shift of GSAS-II's FCJ profile when it uses one Gauss node
    (NGT = 2, true for this instrument): -(1 - 1/sqrt(3)) (2theta - 2phi_min)."""
    c = np.cos(np.radians(pos_deg)) * np.sqrt(1.0 + shl * shl)
    emin = np.degrees(np.arccos(min(c, 1.0)))
    return -(1.0 - 1.0 / np.sqrt(3.0)) * (pos_deg - emin)


class Ti64Simulator(g2_simulation):
    """Simulates Ti-64 / 316L PXRD patterns from the label-free prior on the
    real data's 2-theta grid and generates causal KGs."""

    def __init__(self, n_patterns, output_dir='output', kg_output_dir=None,
                 seed=42, start_index=0, n_total=None):
        """
        n_patterns     : how many patterns THIS instance will simulate/write
        start_index    : global pattern-id offset for this instance (sharding)
        n_total        : size of the FULL Latin Hypercube design across all
                         shards (identical for every shard of one corpus)
        """
        # ORDER MATTERS: 0=steel, 1=alpha, 2=beta, matching decoder and labels.
        phase_cifs = [STEEL_CIF, ALPHA_CIF, BETA_CIF]
        super().__init__(phase_cifs, INSTPRM, (TTH_MIN, TTH_MAX, None), ibank=1, scale=1000.)
        self.n_patterns = n_patterns
        self.start_index = start_index
        self.n_total = n_total if n_total is not None else n_patterns
        if self.start_index + self.n_patterns > self.n_total:
            raise ValueError(f"start_index ({self.start_index}) + n_patterns ({self.n_patterns}) "
                             f"exceeds n_total ({self.n_total}).")
        self.output_dir = Path(output_dir)
        self.kg_output_dir = Path(kg_output_dir) if kg_output_dir is not None else self.output_dir
        self.seed = seed
        self._generate_samples()

    def _generate_samples(self):
        unit_samples_full = latin_hypercube_sample(self.n_total, PRIOR_N_DIMS, seed=self.seed)
        lo_i, hi_i = self.start_index, self.start_index + self.n_patterns
        self.param_sets = [sample_params(u) for u in unit_samples_full[lo_i:hi_i]]

    def config_gpx_for_simulation(self, gpx_file):
        """One-off project: three phases, one simulated histogram on exactly
        the real data's 2-theta points (np.linspace in GSAS-II with Npoints)."""
        gpx = G2sc.G2Project(newgpx=str(gpx_file))
        names = ('steel', 'alpha', 'beta')
        for cif, name in zip(self.phase_cifs, names):
            gpx.add_phase(cif, phasename=name, fmthint='CIF')
        gpx.add_simulated_powder_histogram("Simulation", iparams=self.iparams, Tmin=TTH_MIN,
                                           Tmax=TTH_MAX, Npoints=N_TTH, ibank=self.ibank,
                                           phases=gpx.phases(), scale=self.scale)
        x = np.asarray(gpx.histogram(0).getdata('x'), float)
        if x.shape != TTH_GRID.shape or np.abs(x - TTH_GRID).max() > 1e-9:
            raise RuntimeError('GSAS-II simulation grid does not match the data grid')
        sp = gpx.histogram(0).data['Sample Parameters']
        sp['Gonio. radius'] = GONIO_RADIUS_MM
        gpx.set_Controls('cycles', 0)
        return gpx

    def update(self, gpx, sample_idx):
        """Set all parameters in GSAS-II for sample sample_idx."""
        params = self.param_sets[sample_idx]
        h = gpx.histogram(0)
        hist_name = h.name

        for i, p in enumerate(PHASE_KEYS):
            ph = gpx.phase(i)
            hap = ph.data['Histograms'][hist_name]
            # phase fraction (GSAS-II phase Scale)
            hap['Scale'] = [params[f'phase_frac_{p}'], False]
            ph.setSampleProfile(0, 'size', 'isotropic', params[f'size_{p}'], LGmix=PRIOR['size_lgmix'])
            ph.setSampleProfile(0, 'microstrain', 'isotropic', params[f'strain_{p}'],
                                LGmix=PRIOR['mustrain_lgmix'])
            cell = ph.data['General']['Cell']
            a = params[f'lat_a_{p}']
            c = params.get(f'lat_c_{p}', a)
            cell[1], cell[2], cell[3] = a, a, c
            # cylindrical spherical harmonics, GSAS-II names C(L,N)
            order = PRIOR['sh_orders'][i]
            coeffs = {f'C({L},{N})': params[f'sh_{p}_C({L},{N})'] for L, N in sh_terms(_LAUE[p], order)}
            hap['Pref.Ori.'] = ['SH', 1.0, False, [0, 0, 1], order, coeffs, [''], 0.1]
            for atom in ph.atoms():
                atom.uiso = params[f'uiso_{p}']

        # instrument zero; remaining profile parameters fixed at CeO2 calibration
        ip = h.data['Instrument Parameters'][0]
        ip['Zero'][1] = params['zero_shift']
        ip['Lam'][1] = params['wavelength']
        sp = h.data['Sample Parameters']
        sp['DisplaceX'] = [params['displace_x'], False]
        sp['DisplaceY'] = [params['displace_y'], False]
        sp['Scale'] = [params['scale_factor'], False]

        # background: chebyschev-1, 7 terms, over the 2-theta grid
        bkg = h.data['Background'][0]
        bkg[:] = ['chebyschev-1', False, N_BKG] + [0.0] * N_BKG
        bkg_dc = params['bkg_frac'] * params['scale_factor'] * 5000.0
        bkg[3] = bkg_dc
        for ci in range(1, N_BKG):
            bkg[3 + ci] = params[f'bkg_c{ci}_frac'] * bkg_dc
        return gpx

    def _simulate_single(self, gpx, sample_idx):
        gpx = self.update(gpx, sample_idx)
        with contextlib.redirect_stdout(None):
            gpx.do_refinements(makeBack=False)
        h = gpx.histogram(0)
        x = np.ma.getdata(h.getdata('x')).copy()
        ycalc = np.ma.getdata(h.getdata('ycalc')).copy()
        background = np.ma.getdata(h.getdata('background')).copy()
        refls = {k: np.array(v['RefList']).copy() for k, v in h.reflections().items()
                 if 'RefList' in v and len(v['RefList'])}
        return x, ycalc, background, refls

    def extract_peaks(self, ref_list, phase_key, params):
        """Per-reflection numbers from GSAS-II's RefList, in 2-theta units,
        with each width split into the sources that make it."""
        lam = params['wavelength']
        uiso = params[f'uiso_{phase_key}']
        size_um, mustrain = params[f'size_{phase_key}'], params[f'strain_{phase_key}']
        smx, mmx = PRIOR['size_lgmix'], PRIOR['mustrain_lgmix']
        U, V, W, X, Y, Z = (INST[k] for k in ('U', 'V', 'W', 'X', 'Y', 'Z'))
        peaks = []
        for ref in ref_list:
            h, k, l, mult = int(ref[0]), int(ref[1]), int(ref[2]), int(ref[3])
            d, pos, sig, gam = float(ref[4]), float(ref[5]), float(ref[6]), float(ref[7])
            fc2, icorr, prfo = float(ref[9]), float(ref[11]), float(ref[12])
            th = np.radians(pos / 2.0)
            tan_t, cos_t = np.tan(th), np.cos(th)
            bragg = 2.0 * np.degrees(np.arcsin(lam / (2.0 * d)))
            sgam = 1.8 * lam / (np.pi * size_um * cos_t)               # size FWHM, centideg
            mgam = 0.018 * mustrain * tan_t / np.pi                     # strain FWHM, centideg
            dw = np.exp(-16.0 * np.pi ** 2 * uiso / (4.0 * d * d))      # on |F|^2
            peaks.append({
                'h': h, 'k': k, 'l': l, 'multiplicity': mult, 'd_spacing': d,
                'bragg_position': bragg, 'position': pos,
                'zero_shift': params['zero_shift'],
                'fc2_gsas': fc2, 'f2_static': fc2 / dw, 'dw_factor': dw,
                'sig_total': sig, 'gam_total': gam,
                'inst_sig': U * tan_t ** 2 + V * tan_t + W, 'inst_gam': X / cos_t + Y * tan_t + Z,
                'size_sig': (sgam * (1 - smx)) ** 2 / (8 * np.log(2)), 'size_gam': sgam * smx,
                'strain_sig': (mgam * (1 - mmx)) ** 2 / (8 * np.log(2)), 'strain_gam': mgam * mmx,
                'size_fwhm': sgam / 100.0, 'strain_fwhm': mgam / 100.0,
                'fcj_offset': fcj_offset_deg(pos, SHL_EFF),
                'lorentz': 1.0 / (2.0 * np.sin(th) ** 2 * cos_t),
                'polarization': polarization(INST['Polariz.'], pos, INST.get('Azimuth', 0.0)),
                'icorr': icorr, 'prfo': prfo,
            })
        return peaks

    def build_kg(self, pattern_id, params, peaks_by_phase):
        """Assemble the JSON-LD causal knowledge graph for one pattern."""
        pid = f"p{pattern_id:05d}"
        _s = [params[f"phase_frac_{p}"] for p in PHASE_KEYS]
        _tot = sum(_s) or 1.0
        _scale_frac = {p: v / _tot for p, v in zip(PHASE_KEYS, _s)}
        _wt_frac = dict(zip(PHASE_KEYS, scale_to_weight([_scale_frac[p] for p in PHASE_KEYS],
                                                         phases=PHASE_KEYS)))
        ref = lambda kind, p=None: {"@id": f"xrdsim:{kind}_{p}_{pid}" if p else f"xrdsim:{kind}_{pid}"}

        # phases
        phases = []
        for p in PHASE_KEYS:
            node = {"@id": f"xrdsim:Phase_{p}_{pid}", "@type": "xrdsim:CrystallinePhase",
                    "rdfs:label": PHASE_LABEL[p], "xrdsim:hasSpaceGroup": SPACE_GROUP[p],
                    "xrdsim:latticeParameterA": _r(params[f'lat_a_{p}'], 12)}
            if f'lat_c_{p}' in params:
                node["xrdsim:latticeParameterC"] = _r(params[f'lat_c_{p}'], 12)
            phases.append(node)

        phase_fractions = []
        for p in PHASE_KEYS:
            node = {"@id": f"xrdsim:PhaseFrac_{p}_{pid}", "@type": "xrdsim:PhaseFraction",
                    "xrdsim:ofPhase": ref('Phase', p),
                    "xrdsim:phaseScaleFraction": _r(_scale_frac[p], 12),
                    "xrdsim:weightFraction": round(_wt_frac[p], 8),
                    "xrdsim:cellMass": round(CELL_MASS[p], 4)}
            if p != 'steel':
                node["xrdsim:fractionBasis"] = "mass"
            phase_fractions.append(node)

        # per-phase microstructural causes
        features = []
        for i, p in enumerate(PHASE_KEYS):
            features.append({"@id": f"xrdsim:Size_{p}_{pid}", "@type": "xrdsim:CrystalliteSize",
                             "rdfs:label": f"Crystallite size ({p})", "xrdsim:qualityOf": ref('Phase', p),
                             "xrdsim:hasValue": _r(params[f'size_{p}'], 10), "xrdsim:hasUnit": "um",
                             "xrdsim:lorentzianMixingFraction": PRIOR['size_lgmix']})
            features.append({"@id": f"xrdsim:Strain_{p}_{pid}", "@type": "xrdsim:Microstrain",
                             "rdfs:label": f"Microstrain ({p})", "xrdsim:qualityOf": ref('Phase', p),
                             "xrdsim:hasValue": _r(params[f'strain_{p}'], 10),
                             "xrdsim:hasUnit": "GSAS-II_microstrain",
                             "xrdsim:lorentzianMixingFraction": PRIOR['mustrain_lgmix']})
            order = PRIOR['sh_orders'][i]
            coeff_nodes = [{"@type": "xrdsim:SphericalHarmonicsCoefficient",
                            "xrdsim:harmonicL": L, "xrdsim:harmonicN": N, "g2:parameter": f"C({L},{N})",
                            "xrdsim:hasValue": _r(params[f'sh_{p}_C({L},{N})'], 12)}
                           for L, N in sh_terms(_LAUE[p], order)]
            features.append({"@id": f"xrdsim:Texture_{p}_{pid}", "@type": "xrdsim:SphericalHarmonicsTexture",
                             "rdfs:label": f"Texture ({p}), cylindrical spherical harmonics",
                             "xrdsim:qualityOf": ref('Phase', p),
                             "xrdsim:sphericalHarmonicsOrder": order, "xrdsim:sampleSymmetry": "cylindrical",
                             "xrdsim:laueClass": _LAUE[p],
                             "xrdsim:minimumPoleDensity": PRIOR['sh_min_pole_density'],
                             "xrdsim:hasSphericalHarmonicsCoefficient": coeff_nodes,
                             "xrdsim:governedBy": {"@id": "xrdsim:SphericalHarmonicsTextureModel"}})
            features.append({"@id": f"xrdsim:ADP_{p}_{pid}", "@type": "xrdsim:IsotropicADP",
                             "rdfs:label": f"Uiso ({p})", "xrdsim:qualityOf": ref('Phase', p),
                             "xrdsim:hasValue": _r(params[f'uiso_{p}'], 10), "xrdsim:hasUnit": "angstrom_squared",
                             "xrdsim:bIso": _r(8 * np.pi ** 2 * params[f'uiso_{p}'])})

        # instrument and geometry causes
        instrument = [
            {"@id": f"xrdsim:IRF_{pid}", "@type": "xrdsim:InstrumentResponseFunction",
             "rdfs:label": "Instrument profile, CeO2 calibration (pyFAI axis)",
             "xrdsim:cagliotiU": INST['U'], "xrdsim:cagliotiV": INST['V'], "xrdsim:cagliotiW": INST['W'],
             "xrdsim:cagliotiX": INST['X'], "xrdsim:cagliotiY": INST['Y'],
             "xrdsim:polarizationFraction": INST['Polariz.'],
             "xrdsim:governedBy": {"@id": "xrdsim:GSASIICWInstrumentProfile"}, "xrdsim:file": PRIOR['instprm']},
            {"@id": f"xrdsim:AxialDiv_{pid}", "@type": "xrdsim:AxialDivergence",
             "g2:shl": INST.get('SH/L', 0.002), "g2:shlEffective": SHL_EFF,
             "xrdsim:governedBy": {"@id": "xrdsim:FingerCoxJephcoatModel"}},
            {"@id": f"xrdsim:Polarization_{pid}", "@type": "xrdsim:BeamPolarization",
             "xrdsim:hasValue": INST['Polariz.'], "xrdsim:hasUnit": "fraction",
             "rdfs:comment": f"GSASIIpwd.Polarization at azimuth {INST.get('Azimuth', 0.0)} deg"},
            {"@id": f"xrdsim:Wavelength_{pid}", "@type": "xrdsim:Wavelength",
             "xrdsim:wavelengthValue": params['wavelength'], "xrdsim:nominalWavelength": PRIOR['wavelength_cal']},
            {"@id": f"xrdsim:Geometry_{pid}", "@type": "xrdsim:DebyeScherrerGeometry",
             "xrdsim:gonioRadius": GONIO_RADIUS_MM},
            {"@id": f"xrdsim:Displacement_{pid}", "@type": "xrdsim:SampleDisplacement",
             "xrdsim:displaceX": params['displace_x'], "xrdsim:displaceY": params['displace_y'],
             "xrdsim:hasUnit": "um", "xrdsim:governedBy": {"@id": "xrdsim:DebyeScherrerDisplacementRelation"}},
            {"@id": f"xrdsim:ZeroError_{pid}", "@type": "xrdsim:ZeroPointError",
             "xrdsim:hasValue": round(params['zero_shift'], 7), "xrdsim:hasUnit": "deg_2theta"},
        ]
        pattern_dev = [
            {"@id": f"xrdsim:ZeroShift_{pid}", "@type": "xrdsim:ZeroPointShift",
             "xrdsim:shiftMagnitude": round(params['zero_shift'], 7),
             "xrdsim:causedByInstrument": ref('ZeroError'),
             "xrdsim:governedBy": {"@id": "xrdsim:ZeroOffsetRelation"}},
            {"@id": f"xrdsim:DisplacementShift_{pid}", "@type": "xrdsim:BeamAxisDisplacementShift",
             "xrdsim:causedByInstrument": ref('Displacement'),
             "xrdsim:governedBy": {"@id": "xrdsim:DebyeScherrerDisplacementRelation"}},
        ]

        # reflections and per-peak causal links
        reflections = []
        for p, peak_list in peaks_by_phase.items():
            for pk in peak_list:
                hkl = f"{pk['h']}_{pk['k']}_{pk['l']}"
                rid = lambda kind: f"xrdsim:{kind}_{hkl}_{p}_{pid}"
                dev = [
                    {"@id": rid('SizeBr'), "@type": "xrdsim:SizeBroadening",
                     "xrdsim:broadeningContribution": _r(pk['size_fwhm']),
                     "xrdsim:lorentzianFWHMCentideg": _r(pk['size_gam']),
                     "xrdsim:gaussianVarianceCentideg2": _r(pk['size_sig']),
                     "xrdsim:causedByFeature": ref('Size', p),
                     "xrdsim:governedBy": {"@id": "xrdsim:GSASIIIsotropicSizeModel"}},
                    {"@id": rid('StrainBr'), "@type": "xrdsim:StrainBroadening",
                     "xrdsim:broadeningContribution": _r(pk['strain_fwhm']),
                     "xrdsim:gaussianVarianceCentideg2": _r(pk['strain_sig']),
                     "xrdsim:lorentzianFWHMCentideg": _r(pk['strain_gam']),
                     "xrdsim:causedByFeature": ref('Strain', p),
                     "xrdsim:governedBy": {"@id": "xrdsim:GSASIIIsotropicMicrostrainModel"}},
                    {"@id": rid('InstBr'), "@type": "xrdsim:InstrumentalBroadening",
                     "xrdsim:gaussianVarianceCentideg2": _r(pk['inst_sig']),
                     "xrdsim:lorentzianFWHMCentideg": _r(pk['inst_gam']),
                     "xrdsim:causedByInstrument": ref('IRF'),
                     "xrdsim:governedBy": {"@id": "xrdsim:GSASIICWInstrumentProfile"}},
                    {"@id": rid('Asym'), "@type": "xrdsim:AxialDivergenceAsymmetry",
                     "xrdsim:apparentMaximumOffsetDeg": _r(pk['fcj_offset']),
                     "xrdsim:causedByInstrument": ref('AxialDiv'),
                     "xrdsim:governedBy": {"@id": "xrdsim:FingerCoxJephcoatModel"}},
                    {"@id": rid('DW'), "@type": "xrdsim:DebyeWallerEffect",
                     "xrdsim:intensityFactor": _r(pk['dw_factor']),
                     "xrdsim:causedByFeature": ref('ADP', p),
                     "xrdsim:governedBy": {"@id": "xrdsim:DebyeWallerRelation"}},
                    {"@id": rid('TexEff'), "@type": "xrdsim:TextureEffect",
                     "xrdsim:intensityFactor": _r(pk['prfo']),
                     "xrdsim:causedByFeature": ref('Texture', p),
                     "xrdsim:governedBy": {"@id": "xrdsim:SphericalHarmonicsTextureModel"}},
                ]
                reflections.append({
                    "@id": rid('Peak'), "@type": "xrdsim:DiffractionPeak",
                    "xrdsim:belongsToPhase": ref('Phase', p),
                    "xrdsim:h_index": pk['h'], "xrdsim:k_index": pk['k'], "xrdsim:l_index": pk['l'],
                    "xrdsim:hasDSpacing": {"@type": "xrdsim:InterplanarSpacing",
                                           "xrdsim:dSpacingValue": _r(pk['d_spacing'], 9)},
                    "xrdsim:expectedPosition": _r(pk['bragg_position'], 9),
                    "xrdsim:observedPosition": _r(pk['position'], 9),
                    "xrdsim:hasMultiplicity": pk['multiplicity'],
                    "xrdsim:hasStructureFactorSquared": _r(pk['f2_static']),
                    "xrdsim:gsasFcalcSquared": _r(pk['fc2_gsas']),
                    "xrdsim:hasDebyeWallerFactor": _r(pk['dw_factor']),
                    "xrdsim:hasTextureCorrection": _r(pk['prfo']),
                    "xrdsim:lorentzFactor": _r(pk['lorentz']),
                    "xrdsim:polarizationFactor": _r(pk['polarization']),
                    "xrdsim:gsasIntensityCorrection": _r(pk['icorr']),
                    "xrdsim:totalGaussianVarianceCentideg2": _r(pk['sig_total']),
                    "xrdsim:totalLorentzianFWHMCentideg": _r(pk['gam_total']),
                    "xrdsim:hasPeakDeviation": dev,
                })

        bkg_dc = params['bkg_frac'] * params['scale_factor'] * 5000.0
        bkg_coeffs = [bkg_dc] + [params[f'bkg_c{ci}_frac'] * bkg_dc for ci in range(1, N_BKG)]
        background_model = {
            "@id": f"xrdsim:Bkg_{pid}", "@type": "xrdsim:PolynomialBackground",
            "xrdsim:hasPolynomialType": "chebyschev-1", "xrdsim:hasCoefficientCount": N_BKG,
            "xrdsim:hasBackgroundCoefficient": ", ".join(f"{c:.12g}" for c in bkg_coeffs),
            "xrdsim:backgroundFraction": _r(params['bkg_frac'], 12),
        }
        noise = {"@id": f"xrdsim:Noise_{pid}", "@type": "xrdsim:CountingNoise",
                 "rdfs:comment": "Noise-free GSAS-II pattern; counting noise is added at training time."}

        x_beta = params.get('prior_xV_beta', float('nan'))
        return {
            "@context": JSONLD_CONTEXT,
            "@id": f"xrdsim:Pattern_{pid}",
            "@type": "xrdsim:SimulatedPattern",
            "rdfs:label": f"Simulated Ti-64 Pattern {pid}",
            "xrdsim:kgVersion": KG_VERSION,
            "xrdsim:producedFrom": {"@id": f"xrdsim:Specimen_{pid}", "@type": "xrdsim:PowderSpecimen",
                                    "xrdsim:hasPhase": phases, "xrdsim:hasPhaseFraction": phase_fractions},
            "xrdsim:hasReflection": reflections,
            "xrdsim:hasPatternDeviation": pattern_dev,
            "xrdsim:hasBackgroundModel": background_model,
            "xrdsim:hasNoiseContribution": noise,
            "xrdsim:microstructuralFeatures": features,
            "xrdsim:hasInstrumentalConfig": instrument,
            "xrdsim:simulationParameters": {
                "@type": "xrdsim:SimulationSettings",
                "xrdsim:wavelength": params['wavelength'], "xrdsim:wavelengthUnit": "angstrom",
                "xrdsim:xAxisQuantity": "2theta", "xrdsim:xAxisUnit": "degree",
                "xrdsim:twoThetaMin": TTH_MIN, "xrdsim:twoThetaMax": TTH_MAX, "xrdsim:points": N_TTH,
                "xrdsim:intensityNormalization": "max_equals_one",
                "xrdsim:instrumentProfile": {"xrdsim:U": INST['U'], "xrdsim:V": INST['V'], "xrdsim:W": INST['W'],
                                             "xrdsim:X": INST['X'], "xrdsim:Y": INST['Y'], "xrdsim:Z": INST.get('Z', 0.0),
                                             "g2:shl": SHL_EFF},
                "xrdsim:scaleFactorValue": round(params['scale_factor'], 4),
                "xrdsim:zeroShift": _r(params['zero_shift'], 12),
                "xrdsim:displaceX": params['displace_x'], "xrdsim:displaceY": params['displace_y'],
                "xrdsim:sourceRow": -1,
                "xrdsim:samplingPrior": "ti64_sampling_prior.PRIOR (label-free)",
                "xrdsim:priorBranch": params['prior_branch'],
                "xrdsim:priorTemperatureC": round(params['prior_T_C'], 2),
                "xrdsim:priorVanadiumInBetaWtPct": (None if not np.isfinite(x_beta) else round(x_beta, 3)),
            },
        }

    def run(self):
        """Simulate all patterns and write pattern.npy + kg.jsonld."""
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.kg_output_dir.mkdir(parents=True, exist_ok=True)
        spec_path = self.output_dir / 'prior_spec.json'
        spec = {'prior': PRIOR, 'n_dims': PRIOR_N_DIMS, 'seed': self.seed, 'n_total': self.n_total,
                'two_theta_grid': [TTH_MIN, TTH_MAX, N_TTH], 'kg_version': KG_VERSION}
        if spec_path.exists():
            old = json.loads(spec_path.read_text())
            if json.dumps(old, sort_keys=True, default=str) != json.dumps(
                    json.loads(json.dumps(spec, default=str)), sort_keys=True, default=str):
                raise RuntimeError(f'{spec_path} exists with a DIFFERENT prior/design -- shards of one '
                                   'corpus must share prior, seed, n_total and grid.')
        else:
            spec_path.write_text(json.dumps(spec, indent=2, default=str))

        for gid in range(self.start_index, self.start_index + self.n_patterns):
            for root in (self.output_dir, self.kg_output_dir):
                if (root / f"pattern_{gid:05d}").exists():
                    raise FileExistsError(f"{root / f'pattern_{gid:05d}'} already exists - refusing to overwrite.")

        with tempfile.TemporaryDirectory() as tmp:
            gpx = self.config_gpx_for_simulation(gpx_file=Path(tmp) / "ti64_sim.gpx")
            for i in tqdm(range(self.n_patterns), desc="Simulating"):
                pattern_id = self.start_index + i
                x, ycalc, background, refls = self._simulate_single(gpx, i)
                params = self.param_sets[i]
                peaks_by_phase = {p: self.extract_peaks(refls[p], p, params) for p in PHASE_KEYS if p in refls}
                kg = self.build_kg(pattern_id, params, peaks_by_phase)
                ids = self._collect_ids(kg)
                if len(ids) != len(set(ids)):
                    raise RuntimeError(f"Duplicate @id(s) in pattern {pattern_id}")

                i_max = float(np.max(ycalc))
                norm = i_max if i_max > 0 else 1.0
                pdir = self.output_dir / f"pattern_{pattern_id:05d}"
                pdir.mkdir(exist_ok=True)
                np.save(pdir / "pattern.npy", np.column_stack((x, ycalc / norm, background / norm)))
                kdir = self.kg_output_dir / f"pattern_{pattern_id:05d}"
                kdir.mkdir(exist_ok=True)
                with open(kdir / "kg.jsonld", 'w') as f:
                    json.dump(kg, f, indent=1)

        print(f"\nDone. {self.n_patterns} patterns (global ids {self.start_index}.."
              f"{self.start_index + self.n_patterns - 1}): patterns -> {self.output_dir}/, KGs -> {self.kg_output_dir}/")

    @staticmethod
    def _collect_ids(node):
        ids = []
        if isinstance(node, dict):
            if "@id" in node and "@type" in node:
                ids.append(node["@id"])
            for v in node.values():
                ids.extend(Ti64Simulator._collect_ids(v))
        elif isinstance(node, list):
            for item in node:
                ids.extend(Ti64Simulator._collect_ids(item))
        return ids


def main():
    N_TOTAL = 50000           # full corpus / LHS design size (shared across shards)
    START_INDEX = 0           # first global pattern id produced by this run
    N_PATTERNS = 50000        # number of patterns simulated by this run
    OUTPUT_DIR = str(paths.PATTERNS)
    KG_OUTPUT_DIR = str(paths.KG)
    SEED = 42                 # LHS seed (keep fixed across shards)
    if len(sys.argv) > 1:     # optional: start_index n_patterns [output_dir kg_dir n_total]
        START_INDEX, N_PATTERNS = int(sys.argv[1]), int(sys.argv[2])
        if len(sys.argv) > 4:
            OUTPUT_DIR, KG_OUTPUT_DIR = sys.argv[3], sys.argv[4]
        if len(sys.argv) > 5:
            N_TOTAL = int(sys.argv[5])
    Ti64Simulator(n_patterns=N_PATTERNS, output_dir=OUTPUT_DIR, kg_output_dir=KG_OUTPUT_DIR,
                  seed=SEED, start_index=START_INDEX, n_total=N_TOTAL).run()


if __name__ == '__main__':
    main()
