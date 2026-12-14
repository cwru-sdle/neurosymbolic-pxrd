"""
xrd_decoder_model.py

The decoder: a latent dict of physical parameters in, a calculated powder
pattern on the data's own 2-theta grid out. No learned weights, no
resampling. It follows GSAS-II's CW intensity chain (GetReflPos,
StructureFactor2, GetIntensityCorr, GetSampleSigGam, getPowderProfile in
GSASIIstrMath.py; getWidthsCW, getFCJVoigt3 in GSASIIpwd.py) term by term,
so that for the same parameters it returns GSAS-II's pattern.

Each latent reaches only the part of the calculation the ontology says it
causes (ontology/xrd-sim.ttl, causedByFeature):

    CrystalliteSize             -> SizeBroadening      (peak width)
    Microstrain                 -> StrainBroadening    (peak width)
    AtomicDisplacementParameter -> DebyeWallerEffect   (|F|^2)
    PreferredOrientation        -> TextureEffect       (March-Dollase r, or
                                                        SH coefficients C(L,N))

Lattice parameters set peak positions, phase fractions the phase scales,
and the instrument/sample-geometry terms (zero, DisplaceX/Y, Caglioti U..Z,
SH/L) are shared by all phases.

build_ti64_decoder_2theta() sets up the three phases used in the paper:
the 316L steel container, alpha-Ti and beta-Ti, with the CeO2-calibrated
instrument (instrument_ceo2_pyfai.instprm) as default.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn

from symbolic_xrd_decoder import (
    AtomicSite,
    expand_sites,
    ReflectionTable,
    chebyshev_background,
    d_spacing,
    fcj_max_terms_for,
    fcj_node_tables,
    fprime_table,
    generate_reflections,
    gsas_dsp2pos_cw,
    gsas_fcj_profile,
    gsas_peak_window,
    gsas_refl_pos_cw,
    gsas_refl_sig_gam_cw,
    gsas_sample_sig_gam,
    lorentz_factor_2theta,
    march_dollase_factor,
    polarization_factor_2theta,
    sh_coeff_names,
    sh_po_factor,
    sig_gam_to_fwhm_deg,
    structure_factor_sq,
    two_theta_from_d,
)

# forward() looks up march_dollase_factor and sh_po_factor in this module's
# namespace at call time, so a test can swap them (e.g. to inject refined
# per-reflection texture factors). Keep the calls by bare name.


# Instrument profiles

# instrument_ceo2_pyfai.instprm: CeO2 (NIST SRM 674b) on the pyFAI 2-theta
# axis (det0.poni, azimint.json), LeBail fit.
INSTRUMENT_CEO2_PYFAI = dict(
    Lam=0.1839, Zero=0.0, Polariz=0.99, Azimuth=0.0,
    U=7.109107619235988, V=0.006006909773587591, W=1.5250923663320723,
    X=0.5190595365670371, Y=0.8152870950438106, Z=0.0, SHL=0.002,
)

# instrument_prm_081723.instprm: instrument profile of the reference
# refinements (Whitney et al. 2025).
INSTRUMENT_081723 = dict(
    Lam=0.1839, Zero=0.0, Polariz=0.99, Azimuth=0.0,
    U=-19.23192859509385, V=0.05007887573379279, W=2.482299754986471,
    X=0.5110400838570346, Y=0.2975042896773856, Z=0.0, SHL=0.002,
)


def read_instprm(path: str) -> dict:
    """GSAS-II .instprm -> the dict used here (keys Lam, Zero, Polariz,
    Azimuth, U, V, W, X, Y, Z, SHL)."""
    raw = {}
    for line in open(path):
        if ':' in line and not line.lstrip().startswith('#'):
            k, v = line.split(':', 1)
            raw[k.strip()] = v.strip()
    f = lambda k, d=0.0: float(raw.get(k, d))
    return dict(Lam=f('Lam'), Zero=f('Zero'), Polariz=f('Polariz.', 0.99),
                Azimuth=f('Azimuth'), U=f('U'), V=f('V'), W=f('W'), X=f('X'),
                Y=f('Y'), Z=f('Z'), SHL=f('SH/L', 0.002))


# Cell geometry

def _direct_lattice_vectors(a, b, c, alpha, beta, gamma):
    """Cartesian cell vectors: a along x, b in the xy plane. Angles in degrees."""
    al, be, ga = torch.deg2rad(alpha), torch.deg2rad(beta), torch.deg2rad(gamma)
    ca, cb, cg, sg = torch.cos(al), torch.cos(be), torch.cos(ga), torch.sin(ga)
    zero = torch.zeros_like(a)
    a_vec = torch.stack([a, zero, zero])
    b_vec = torch.stack([b * cg, b * sg, zero])
    cx = c * cb
    cy = c * (ca - cb * cg) / sg
    cz = torch.sqrt(torch.clamp(c**2 - cx**2 - cy**2, min=1e-12))
    return a_vec, b_vec, torch.stack([cx, cy, cz])


def _reciprocal_lattice_vectors(a_vec, b_vec, c_vec):
    V = torch.dot(a_vec, torch.cross(b_vec, c_vec, dim=0))
    return (torch.cross(b_vec, c_vec, dim=0) / V,
            torch.cross(c_vec, a_vec, dim=0) / V,
            torch.cross(a_vec, b_vec, dim=0) / V)


def reciprocal_metric(a, b, c, alpha, beta, gamma) -> torch.Tensor:
    """G = reciprocal metric tensor (GSASIIlattice.cell2Gmat()[0])."""
    rs = _reciprocal_lattice_vectors(*_direct_lattice_vectors(a, b, c, alpha, beta, gamma))
    R = torch.stack(rs)                       # rows a*, b*, c*
    return R @ R.T


def plane_normal_unit(hkl: torch.Tensor, a, b, c, alpha, beta, gamma) -> torch.Tensor:
    """Unit reciprocal-lattice vector (the plane normal) for each hkl row."""
    a_s, b_s, c_s = _reciprocal_lattice_vectors(
        *_direct_lattice_vectors(a, b, c, alpha, beta, gamma))
    G = hkl[:, 0:1] * a_s + hkl[:, 1:2] * b_s + hkl[:, 2:3] * c_s
    return G / torch.norm(G, dim=1, keepdim=True).clamp(min=1e-12)


def direct_axis_unit(uvw: torch.Tensor, a, b, c, alpha, beta, gamma) -> torch.Tensor:
    """Unit vector along the real-space direction [uvw] (March-Dollase axis)."""
    a_vec, b_vec, c_vec = _direct_lattice_vectors(a, b, c, alpha, beta, gamma)
    v = uvw[0] * a_vec + uvw[1] * b_vec + uvw[2] * c_vec
    return v / torch.norm(v).clamp(min=1e-12)


# Phases

@dataclass
class PhaseSpec:
    """What stays fixed for a phase: symmetry, sites, nominal cell (used only
    to enumerate the hkl families), texture model, and the GSAS-II LGmix
    split of size and strain broadening (0 = all Gaussian).

    texture_model 'MD' uses {p}__pref_ori_r along preferred_axis_hkl;
    'SH' uses cylindrical spherical harmonics of order sh_order with
    coefficients {p}__C(L,N) (GSAS-II names, e.g. steel__C(4,1)).
    """
    name: str
    crystal_system: str
    sites: List[AtomicSite]
    nominal_a: float
    nominal_b: float
    nominal_c: float
    nominal_alpha: float = 90.0
    nominal_beta: float = 90.0
    nominal_gamma: float = 90.0
    preferred_axis_hkl: Tuple[float, float, float] = (0.0, 0.0, 1.0)
    size_mx: float = 0.0
    mustrain_mx: float = 0.0
    laue: Optional[str] = None           # 'm3m' or '6/mmm'
    texture_model: str = 'MD'            # 'MD' or 'SH'
    sh_order: int = 0

    @property
    def sh_terms(self) -> List[Tuple[int, int]]:
        if self.texture_model != 'SH' or not self.sh_order:
            return []
        return sh_coeff_names(self.laue, self.sh_order)

    def sh_keys(self) -> List[str]:
        return [f"{self.name}__C({L},{N})" for L, N in self.sh_terms]


# Decoder

class SymbolicXRDDecoder2Theta(nn.Module):
    """Latent dict -> calculated pattern on the given 2-theta grid (degrees).

    Latent keys, per phase (prefixed with the phase name):
        {p}__lat_a, {p}__lat_c, {p}__lat_b   Angstrom (c and b default to a)
        {p}__crystallite_size                Angstrom
        {p}__microstrain                     fractional (1e-3, not 1000)
        {p}__b_iso                           Angstrom^2 (8 pi^2 Uiso)
        {p}__pref_ori_r                      March-Dollase r (texture_model 'MD')
        {p}__C(L,N)                          SH coefficients (texture_model 'SH'), default 0
        {p}__texture_override                optional (n_hkl,) texture factor per reflection,
                                             replaces the texture model
    Shared:
        phase_fractions   (n_phases,) phase scales (GSAS-II phase Scale, or fractions)
        scale_factor      histogram scale
        bkg_coeffs        (n,) chebyschev-1 coefficients over the grid
        zero_shift        degrees (instrument Zero)
        displace_x, displace_y   microns, GSAS-II DisplaceX/DisplaceY (default 0)
        caglioti_U..Z     instprm units (centidegrees); default: the instrument
        wavelength        Angstrom; default: the instrument

    Returns {"two_theta", "intensity", "peaks_only", "background", "aux"},
    with per-reflection quantities for each phase in aux[phase].
    """

    def __init__(
        self,
        phases: List[PhaseSpec],
        two_theta_grid: torch.Tensor,
        instrument: Optional[dict] = None,
        wavelength: Optional[float] = None,
        limits: Optional[Tuple[float, float]] = None,
        gonio_radius_mm: float = 200.0,
        goniometer: Tuple[float, float, float] = (0.0, 0.0, 0.0),
        index_range: int = 8,
        include_polarization: bool = True,
        emulate_float32_fcj: bool = True,
        fcj_max_terms: Optional[int] = None,
        fprime: Optional[Dict[str, Tuple[float, float]]] = None,
        d_min_margin: float = 1.15,
    ):
        """
        two_theta_grid  the data's 2-theta points, used as they are.
        instrument      dict from read_instprm (default: CeO2 / pyFAI file).
        limits          histogram limits (GSAS-II 'Limits'); default the grid
                        ends. A family is in the pattern when
                        limits[0] < 2 asind(lambda/2d) + Zero < limits[1]
                        and d >= lambda / (2 sin(limits[1]/2)) (GSAS-II's
                        dmin for GenHLaue, which ignores Zero).
        gonio_radius_mm GSAS-II 'Gonio. radius' (only DisplaceX/R, DisplaceY/R
                        matter).
        goniometer      sample Phi, Chi, Omega (enter the SH texture only).
        emulate_float32_fcj  reproduce GSAS-II's single-precision FCJ centre.
        fcj_max_terms   largest FCJ Gauss table; default from the grid and the
                        instrument's Lorentzian width.
        fprime          {element: (f', f'')}; default GSAS-II's values at the
                        instrument wavelength.
        """
        super().__init__()
        inst = dict(INSTRUMENT_CEO2_PYFAI if instrument is None else instrument)
        if wavelength is not None:
            inst['Lam'] = float(wavelength)
        self.instrument = inst
        self.phases = phases
        self.include_polarization = include_polarization
        self.pola = inst['Polariz']
        self.azimuth_deg = inst['Azimuth']
        self.wavelength = inst['Lam']
        self.shl = max(float(inst['SHL']), 0.002)          # GSAS-II floors SH/L at 0.002
        self.gonio_radius_mm = gonio_radius_mm
        self.goniometer = tuple(goniometer) + (inst['Azimuth'],)
        self.emulate_float32_fcj = emulate_float32_fcj

        grid = two_theta_grid.to(torch.float64)
        self.register_buffer("two_theta_grid", grid)
        lo, hi = (float(grid[0]), float(grid[-1])) if limits is None else limits
        self.limits = (float(lo), float(hi))

        d_min = self.wavelength / (2.0 * math.sin(math.radians(self.limits[1] / 2.0)) * d_min_margin)
        self.reflection_tables: Dict[str, ReflectionTable] = {}
        for phase in phases:
            table = generate_reflections(
                phase.crystal_system,
                phase.nominal_a, phase.nominal_b, phase.nominal_c,
                phase.nominal_alpha, phase.nominal_beta, phase.nominal_gamma,
                d_min=d_min, index_range=index_range, laue=phase.laue,
            )
            self.reflection_tables[phase.name] = table
            self.register_buffer(f"_hkl_{phase.name}", table.hkl)
            self.register_buffer(f"_mult_{phase.name}", table.multiplicity)
            self.register_buffer(f"_equiv_{phase.name}", table.equivalents)
            self.register_buffer(f"_equivmask_{phase.name}", table.equiv_mask)

        species = sorted({s.species for p in phases for s in p.sites})
        self.fprime = dict(fprime) if fprime is not None else fprime_table(self.wavelength, species)

        if fcj_max_terms is None:
            th = math.radians(self.limits[0] / 2.0)
            gam_min = max(inst['X'] / math.cos(th) + inst['Y'] * math.tan(th) + inst['Z'], 0.05)
            fcj_max_terms = fcj_max_terms_for(self.limits[0], self.shl, gam_min)
        ngts, nodes, wts = fcj_node_tables(fcj_max_terms)
        self.register_buffer("_fcj_ngts", ngts)
        self.register_buffer("_fcj_nodes", nodes)
        self.register_buffer("_fcj_wts", wts)

    def latent_keys(self) -> List[str]:
        """Every key forward() reads (optional ones included)."""
        keys = []
        for p in self.phases:
            keys += [f"{p.name}__lat_a"]
            if p.crystal_system in ("hexagonal", "trigonal", "tetragonal", "orthorhombic"):
                keys += [f"{p.name}__lat_c"]
            keys += [f"{p.name}__crystallite_size", f"{p.name}__microstrain", f"{p.name}__b_iso"]
            keys += p.sh_keys() if p.texture_model == 'SH' else [f"{p.name}__pref_ori_r"]
            keys += [f"{p.name}__texture_override"]
        keys += ["phase_fractions", "zero_shift", "displace_x", "displace_y", "scale_factor",
                 "bkg_coeffs", "caglioti_U", "caglioti_V", "caglioti_W", "caglioti_X",
                 "caglioti_Y", "caglioti_Z", "wavelength"]
        return keys

    def _get(self, latent, key, default):
        v = latent.get(key, None)
        if v is None:
            return torch.as_tensor(default, dtype=self.two_theta_grid.dtype,
                                   device=self.two_theta_grid.device)
        return v

    def forward(self, latent: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        x = self.two_theta_grid
        inst = self.instrument
        wl = self._get(latent, "wavelength", inst['Lam'])
        zero = self._get(latent, "zero_shift", inst['Zero'])
        dx_um = self._get(latent, "displace_x", 0.0)
        dy_um = self._get(latent, "displace_y", 0.0)
        U = self._get(latent, "caglioti_U", inst['U'])
        V = self._get(latent, "caglioti_V", inst['V'])
        W = self._get(latent, "caglioti_W", inst['W'])
        X = self._get(latent, "caglioti_X", inst['X'])
        Y = self._get(latent, "caglioti_Y", inst['Y'])
        Z = self._get(latent, "caglioti_Z", inst['Z'])
        scale = self._get(latent, "scale_factor", 1.0)
        fractions = latent["phase_fractions"]
        lo, hi = self.limits
        total = torch.zeros_like(x)
        aux: Dict[str, Dict[str, torch.Tensor]] = {}
        node_tables = (self._fcj_ngts, self._fcj_nodes, self._fcj_wts)

        for i, phase in enumerate(self.phases):
            hkl = getattr(self, f"_hkl_{phase.name}")
            mult = getattr(self, f"_mult_{phase.name}")

            a = latent[f"{phase.name}__lat_a"]
            c = latent.get(f"{phase.name}__lat_c", a)
            b = latent.get(f"{phase.name}__lat_b", a)
            al = torch.tensor(phase.nominal_alpha, dtype=a.dtype, device=a.device)
            be = torch.tensor(phase.nominal_beta, dtype=a.dtype, device=a.device)
            ga = torch.tensor(phase.nominal_gamma, dtype=a.dtype, device=a.device)

            # positions: GetReflPos (Bragg, displacement, zero), and the
            # reflection-list rule of GetHistogramPhaseData (Dsp2pos in limits)
            d = d_spacing(phase.crystal_system, hkl, a, b, c, al, be, ga)
            pos = gsas_refl_pos_cw(d, wl, zero, dx_um, dy_um, self.gonio_radius_mm)
            pos_list = gsas_dsp2pos_cw(d, wl, zero)
            d_min_list = wl / (2.0 * math.sin(math.radians(hi / 2.0)))   # GenHLaue cut (no Zero)
            in_list = ((pos_list > lo) & (pos_list < hi) & (d >= d_min_list)).to(x.dtype)
            pos_rad = torch.deg2rad(pos)

            # |F|^2 with Debye-Waller and f', f''
            f_sq = structure_factor_sq(hkl, d, phase.sites, latent[f"{phase.name}__b_iso"],
                                       fprime=self.fprime)

            # widths at the corrected position
            size_um = latent[f"{phase.name}__crystallite_size"] / 1e4
            mustrain_raw = latent[f"{phase.name}__microstrain"] * 1e6
            s_sig, s_gam, Sgam, Mgam = gsas_sample_sig_gam(
                pos_rad, wl, size_um, mustrain_raw,
                size_mx=phase.size_mx, mustrain_mx=phase.mustrain_mx)
            sig, gam = gsas_refl_sig_gam_cw(pos_rad, U, V, W, X, Y, s_sig, s_gam, Z)

            # texture
            if phase.texture_model == 'SH':
                G = reciprocal_metric(a, b, c, al, be, ga)
                coeffs = [self._get(latent, k, 0.0) for k in phase.sh_keys()]
                texture = sh_po_factor(hkl, phase.laue, G, pos, phase.sh_terms, coeffs,
                                       goniometer=self.goniometer)
            else:
                axis = direct_axis_unit(torch.tensor(phase.preferred_axis_hkl, dtype=a.dtype,
                                                     device=a.device), a, b, c, al, be, ga)
                normals = lambda h, _a=a, _b=b, _c=c, _al=al, _be=be, _ga=ga: (
                    plane_normal_unit(h, _a, _b, _c, _al, _be, _ga))
                texture = march_dollase_factor(
                    hkl, normals, axis, latent[f"{phase.name}__pref_ori_r"],
                    equivalents=getattr(self, f"_equiv_{phase.name}"),
                    equiv_mask=getattr(self, f"_equivmask_{phase.name}"))
            # Optional per-reflection texture factors (one per row of this
            # phase's hkl table), e.g. the Prfo column of a GSAS-II reflection
            # list, replacing the texture model. Used by compare_with_rietveld.py to
            # evaluate a refinement whose texture coefficients were not saved.
            override = latent.get(f"{phase.name}__texture_override", None)
            if override is not None:
                texture = override

            # intensity: GetIntensityCorr x Vst x Lorenz (getPowderProfile)
            ca, cb, cg = (torch.cos(torch.deg2rad(t)) for t in (al, be, ga))
            volume = a * b * c * torch.sqrt(1.0 - ca**2 - cb**2 - cg**2 + 2.0 * ca * cb * cg)
            Vst = 1.0 / volume
            lorentz = lorentz_factor_2theta(pos_rad)
            polarization = polarization_factor_2theta(pos_rad, pola=self.pola,
                                                      azimuth_deg=self.azimuth_deg)
            icorr = scale * torch.clamp(fractions[i], min=1e-12) * mult * texture * Vst * lorentz
            if self.include_polarization:
                icorr = icorr * polarization
            weight = icorr * f_sq * in_list

            # profile: FCJ pseudo-Voigt over GSAS-II's window, per centidegree
            fmin, fmax = gsas_peak_window(pos, sig, gam, self.shl)
            win = ((x.unsqueeze(0) >= (pos - fmin).unsqueeze(1))
                   & (x.unsqueeze(0) < (pos + fmax).unsqueeze(1))).to(x.dtype)
            win = win * (win.sum(-1, keepdim=True) > 1.5).to(x.dtype)   # getFCJVoigt3 needs > 1 point
            profile = gsas_fcj_profile(x, pos, sig, gam, self.shl, node_tables,
                                       emulate_float32=self.emulate_float32_fcj)
            total = total + (weight.unsqueeze(1) * profile * win).sum(dim=0)

            fwhm_g, fwhm_l = sig_gam_to_fwhm_deg(sig, gam)
            aux[phase.name] = {
                "hkl": hkl, "multiplicity": mult, "d": d,
                "two_theta_0_deg": pos, "in_list": in_list,
                "sig_cdeg2": sig, "gam_cdeg": gam,
                "fwhm_gauss_deg": fwhm_g, "fwhm_lorentz_deg": fwhm_l,
                "size_fwhm_deg": Sgam / 100.0, "strain_fwhm_deg": Mgam / 100.0,
                "texture_factor": texture, "f_sq": f_sq,
                "icorr": icorr,            # GSAS-II refl[11] (Icorr x Vst x Lorenz)
                "peak_weight": weight,
                "lorentz": lorentz, "polarization": polarization, "Vst": Vst,
            }

        bkg_coeffs = latent.get("bkg_coeffs", None)
        background = (chebyshev_background(x, bkg_coeffs) if bkg_coeffs is not None
                      else torch.zeros_like(x))
        return {
            "two_theta": x,
            "intensity": total + background,
            "peaks_only": total,
            "background": background,
            "aux": aux,
        }


# Ti-6Al-4V in a 316L container

# symmetry operators of alphap.cif (P 63/m m c), in the CIF's order
P63_MMC_OPS = (
    'x,y,z', 'x-y,x,1/2+z', '-y,x-y,z', '-x,-y,1/2+z', 'y-x,-x,z', 'y,y-x,1/2+z',
    'y-x,y,z', '-x,y-x,1/2+z', '-y,-x,z', 'x-y,-y,1/2+z', 'x,x-y,z', 'y,x,1/2+z',
    '-x,-y,-z', 'y-x,-x,1/2-z', 'y,y-x,-z', 'x,y,1/2-z', 'x-y,x,-z', '-y,x-y,1/2-z',
    'x-y,-y,-z', 'x,x-y,1/2-z', 'y,x,-z', 'y-x,y,1/2-z', '-x,y-x,-z', '-y,-x,1/2-z',
)


def ti64_phases(texture_model: str = 'SH', sh_orders=(8, 4, 4),
                size_mx: float = 1.0, mustrain_mx: float = 0.0) -> List[PhaseSpec]:
    """Three phases, in this order: 0 = steel, 1 = alpha, 2 = beta (the order
    of the Rietveld label columns a_0, a_1, a_2 and of the simulator).

    Sites and nominal cells as in steel.cif, alphap.cif and beta.cif, with
    the CIF coordinates as written (GSAS-II uses them as given). Steel and
    beta sit on exact special positions and are listed in full; alpha's
    rounded 2c coordinate is expanded with the CIF's 24 operators.
    texture_model 'SH' is the reference refinements' model (cylindrical SH,
    order 8 steel / 4 alpha / 4 beta); 'MD' is March-Dollase along steel
    [111], alpha [001], beta [110].

    size_mx, mustrain_mx are GSAS-II's LGmix for size and microstrain. Default
    is Lorentzian size (1.0) and Gaussian microstrain (0.0); the reference
    refinements used 0.0 for both (with size fixed at 1 um), so pass
    size_mx=0.0 to match them.
    """
    steel_sites = [AtomicSite("Fe", x, y, z, 1.0, "4a")
                   for (x, y, z) in ((0.0, 0.0, 0.0), (0.0, 0.5, 0.5), (0.5, 0.0, 0.5), (0.5, 0.5, 0.0))]
    # alphap.cif: one asymmetric site, 2c (0.33333, 0.66667, 0.25), expanded
    # with the 24 operators of P6_3/mmc listed in the CIF, as GSAS-II does
    alpha_sites = expand_sites(
        [AtomicSite(el, 0.33333, 0.66667, 0.25, occ, "2c")
         for el, occ in (("Ti", 0.90), ("V", 0.04), ("Al", 0.06))],
        P63_MMC_OPS, multiplicity=2)
    beta_sites = [AtomicSite(el, x, y, z, occ, "2a")
                  for (x, y, z) in ((0.0, 0.0, 0.0), (0.5, 0.5, 0.5))
                  for el, occ in (("Al", 0.25), ("Ti", 0.25), ("V", 0.50))]
    sh = texture_model == 'SH'
    return [
        PhaseSpec("steel", "cubic", steel_sites, 3.6, 3.6, 3.6,
                  preferred_axis_hkl=(1.0, 1.0, 1.0), laue='m3m',
                  texture_model=texture_model, sh_order=sh_orders[0] if sh else 0,
                  size_mx=size_mx, mustrain_mx=mustrain_mx),
        PhaseSpec("alpha", "hexagonal", alpha_sites, 2.921368, 2.921368, 4.662433,
                  nominal_gamma=120.0, preferred_axis_hkl=(0.0, 0.0, 1.0), laue='6/mmm',
                  texture_model=texture_model, sh_order=sh_orders[1] if sh else 0,
                  size_mx=size_mx, mustrain_mx=mustrain_mx),
        PhaseSpec("beta", "cubic", beta_sites, 3.19, 3.19, 3.19,
                  preferred_axis_hkl=(1.0, 1.0, 0.0), laue='m3m',
                  texture_model=texture_model, sh_order=sh_orders[2] if sh else 0,
                  size_mx=size_mx, mustrain_mx=mustrain_mx),
    ]


def build_ti64_decoder_2theta(
    two_theta_grid: Optional[torch.Tensor] = None,
    instrument: Optional[dict] = None,
    texture_model: str = 'SH',
    sh_orders=(8, 4, 4),
    limits: Optional[Tuple[float, float]] = None,
    gonio_radius_mm: float = 200.0,
    include_polarization: bool = True,
    emulate_float32_fcj: bool = True,
    wavelength: Optional[float] = None,
    size_mx: float = 1.0,
    mustrain_mx: float = 0.0,
) -> SymbolicXRDDecoder2Theta:
    """Decoder for the Ti-6Al-4V / 316L patterns.

    two_theta_grid  the data's own points; default the pyFAI integration of
                    azimint.json: 2000 bin centres over 3-13 deg.
    instrument      default INSTRUMENT_CEO2_PYFAI; INSTRUMENT_081723
                    reproduces the reference refinements (with size_mx=0.0).
    size_mx         LGmix of size broadening: 1.0 (Lorentzian) by default,
                    0.0 in the reference refinements.
    """
    if two_theta_grid is None:
        two_theta_grid = 3.0 + 0.005 * (torch.arange(2000, dtype=torch.float64) + 0.5)
    return SymbolicXRDDecoder2Theta(
        phases=ti64_phases(texture_model, sh_orders, size_mx, mustrain_mx),
        two_theta_grid=two_theta_grid,
        instrument=instrument,
        wavelength=wavelength,
        limits=limits,
        gonio_radius_mm=gonio_radius_mm,
        include_polarization=include_polarization,
        emulate_float32_fcj=emulate_float32_fcj,
    )