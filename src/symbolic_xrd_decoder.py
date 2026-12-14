"""
symbolic_xrd_decoder.py

Physics primitives for the differentiable powder diffraction model. Everything
here is written in 2-theta (degrees or radians, as noted) and d-spacing, the
same domain GSAS-II works in, so each function can be checked line by line
against the GSAS-II routine it was transcribed from. Those routines are named
in the docstrings; module paths refer to the GSAS-II source tree
(GSASII/GSASIIstrMath.py, GSASII/GSASIIpwd.py, GSASII/GSASIIlattice.py,
GSASII/GSASIIElem.py, sources/powsubs/*.for, sources/texturesubs/*.for).

The functions are assembled into a decoder in xrd_decoder_model.py. The
ontology (ontology/xrd-sim.ttl) decides which latent feeds which function:
crystallite size and microstrain only reach the peak widths, B_iso only the
Debye-Waller term, the texture coefficients only the texture factor. That
wiring lives in the decoder; this file just holds the physics.

Modelled exactly as GSAS-II does for CW Debye-Scherrer X-ray data (PXC):
    reflection positions   Bragg + sample displacement (DisplaceX, DisplaceY)
                           + zero                         GetReflPos
    reflection list        families with limits[0] < Dsp2pos < limits[1]
                                                          GetHistogramPhaseData
    |F|^2                  f0 (Cromer-Mann) + f' + i f'', isotropic DW
                                                          StructureFactor2
    widths                 GetSampleSigGam + GetReflSigGamCW (incl. Z)
    texture                March-Dollase (GetPrefOri) or cylindrical
                           spherical harmonics (SHPOcal)
    intensity              scale x mult x Polarization x POcorr x Vst x Lorentz
    profile                Finger-Cox-Jephcoat axial divergence (PSVFCJO) on
                           a TCH pseudo-Voigt (PSVOIGT), evaluated over the
                           same -50/+75 FWHM window (getWidthsCW)
    background             chebyschev-1, not clipped

Not modelled: absorption, extinction, Ka2 and anisotropic size/strain (all
off in the reference refinements).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from itertools import product
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch


# Scattering factors (GSAS-II tables)

# Cromer-Mann coefficients (a1, b1, a2, b2, a3, b3, a4, b4, c), copied from
# GSASII/atmdata.py (XrayFF), which is what GSASIIElem.ScatFac uses.
XRAY_FF: Dict[str, Tuple[float, ...]] = {
    'Fe': (11.7695, 4.7611, 7.3573, 0.3072, 3.5222, 15.3535, 2.3045, 76.8805, 1.0369),
    'Ti': (9.7595, 7.8508, 7.3558, 0.5, 1.6991, 35.6338, 1.9021, 116.105, 1.2807),
    'V':  (10.2971, 6.8657, 7.3511, 0.4385, 2.0703, 26.8938, 2.0571, 102.478, 1.2199),
    'Al': (6.4202, 3.0387, 1.9002, 0.7426, 1.5936, 31.5472, 1.9646, 85.0886, 1.1151),
}

# Resonant terms f', f'' at 0.1839 A (67.4151 keV), from GSASIIElem.FPcalc
# (Cromer & Liberman), exactly what GSASIIstrIO.GetFprime puts in FFtables
# for a histogram at this wavelength. Use fprime_table() for another one.
FPRIME_0p1839: Dict[str, Tuple[float, float]] = {
    'Fe': (0.019742, 0.060627),
    'Ti': (0.005307, 0.029627),
    'V':  (0.008316, 0.035892),
    'Al': (-0.004571, 0.002812),
}


def fprime_table(wavelength: float, elements: Sequence[str]) -> Dict[str, Tuple[float, float]]:
    """f', f'' for each element at this wavelength, computed the way GSAS-II
    does (keV = 12.397639 / lambda, GSASIIElem.FPcalc). Needs GSAS-II; falls
    back to the 0.1839 A table when GSAS-II is not importable and the
    wavelength is within 0.5 % of 0.1839 A (f', f'' change by < 1e-4 there)."""
    try:
        from GSASII import GSASIIElem as G2el
        keV = 12.397639 / wavelength
        out = {}
        for el in elements:
            fp, fpp, _ = G2el.FPcalc(G2el.GetXsectionCoeff(el), keV)
            out[el] = (float(fp), float(fpp))
        return out
    except Exception:
        if abs(wavelength / 0.1839 - 1.0) < 5e-3 and all(e in FPRIME_0p1839 for e in elements):
            return {e: FPRIME_0p1839[e] for e in elements}
        raise


# Lattice geometry

def d_spacing_inv_sq(
    crystal_system: str,
    hkl: torch.Tensor,
    a: torch.Tensor, b: torch.Tensor, c: torch.Tensor,
    alpha: torch.Tensor, beta: torch.Tensor, gamma: torch.Tensor,
) -> torch.Tensor:
    """1/d^2 for a batch of hkl (..., 3). Cell angles in degrees."""
    h, k, l = hkl[..., 0], hkl[..., 1], hkl[..., 2]

    if crystal_system == "cubic":
        return (h**2 + k**2 + l**2) / a**2
    if crystal_system == "tetragonal":
        return (h**2 + k**2) / a**2 + l**2 / c**2
    if crystal_system == "orthorhombic":
        return h**2 / a**2 + k**2 / b**2 + l**2 / c**2
    if crystal_system in ("hexagonal", "trigonal"):
        return (4.0 / 3.0) * (h**2 + h * k + k**2) / a**2 + l**2 / c**2
    if crystal_system == "monoclinic":
        sb = torch.sin(torch.deg2rad(beta))
        cb = torch.cos(torch.deg2rad(beta))
        return (h**2 / a**2 + k**2 * sb**2 / b**2 + l**2 / c**2
                - 2.0 * h * l * cb / (a * c)) / sb**2
    if crystal_system == "triclinic":
        al, be, ga = (torch.deg2rad(x) for x in (alpha, beta, gamma))
        ca, cb, cg = torch.cos(al), torch.cos(be), torch.cos(ga)
        sa, sb, sg = torch.sin(al), torch.sin(be), torch.sin(ga)
        V = a * b * c * torch.sqrt(torch.clamp(
            1.0 - ca**2 - cb**2 - cg**2 + 2.0 * ca * cb * cg, min=1e-12))
        a_s, b_s, c_s = b * c * sa / V, a * c * sb / V, a * b * sg / V
        cas = (cb * cg - ca) / (sb * sg)
        cbs = (ca * cg - cb) / (sa * sg)
        cgs = (ca * cb - cg) / (sa * sb)
        return (h**2 * a_s**2 + k**2 * b_s**2 + l**2 * c_s**2
                + 2 * k * l * b_s * c_s * cas
                + 2 * h * l * a_s * c_s * cbs
                + 2 * h * k * a_s * b_s * cgs)
    raise ValueError(f"unknown crystal system: {crystal_system!r}")


def d_spacing(crystal_system: str, hkl: torch.Tensor,
              a, b, c, alpha, beta, gamma) -> torch.Tensor:
    inv_sq = d_spacing_inv_sq(crystal_system, hkl, a, b, c, alpha, beta, gamma)
    return 1.0 / torch.sqrt(torch.clamp(inv_sq, min=1e-12))


def two_theta_from_d(d: torch.Tensor, wavelength: torch.Tensor) -> torch.Tensor:
    """Bragg's law, 2theta = 2 asin(lambda / 2d), in radians."""
    return 2.0 * torch.asin(torch.clamp(wavelength / (2.0 * d), -1.0, 1.0))


def gsas_refl_pos_cw(d: torch.Tensor, wavelength, zero_deg, displace_x_um=0.0,
                     displace_y_um=0.0, gonio_radius_mm: float = 200.0) -> torch.Tensor:
    """Peak position in degrees, GSASIIstrMath.GetReflPos for a CW
    Debye-Scherrer histogram:

        pos  = 2 asind(lambda / 2d) + Zero
        pos -= const (DisplaceX cosd(pos) + DisplaceY sind(pos)),
               const = 0.09 / (pi R)            (shifts in microns, R in mm)

    The cos/sin are evaluated at bragg + Zero, as in GSAS-II. Only
    DisplaceX/R and DisplaceY/R matter.
    """
    pos = torch.rad2deg(two_theta_from_d(d, wavelength)) + zero_deg
    const = 9.0e-2 / (math.pi * gonio_radius_mm)
    rp = torch.deg2rad(pos)
    return pos - const * (displace_x_um * torch.cos(rp) + displace_y_um * torch.sin(rp))


def gsas_dsp2pos_cw(d: torch.Tensor, wavelength, zero_deg) -> torch.Tensor:
    """GSASIIlattice.Dsp2pos for CW data: 2 asind(min(0.995, lambda/2d)) + Zero.
    GSAS-II uses this (no displacement) to decide which reflections are in
    the histogram's limits when it builds the reflection list."""
    val = torch.clamp(wavelength / (2.0 * d), max=0.995)
    return torch.rad2deg(2.0 * torch.asin(val)) + zero_deg


# Structure factor

@dataclass
class AtomicSite:
    """One atom position in the cell. Every position is listed, not just
    the asymmetric unit, so systematic absences fall out of the
    structure-factor sum without any space-group bookkeeping. Use the
    coordinates exactly as the CIF gives them (GSAS-II does)."""
    species: str
    x: float
    y: float
    z: float
    occupancy: float = 1.0
    wyckoff_letter: str = ""


def expand_sites(asym: List[AtomicSite], ops_xyz: Sequence[str], multiplicity: int) -> List[AtomicSite]:
    """Every symmetry image of the asymmetric-unit sites, each carrying
    occupancy x multiplicity / n_ops. Summing |F| over these is exactly what
    GSASIIstrMath.StructureFactor2 does (sum over all operators, inversion
    included, weighted Mdata/nOps). It matters when the CIF coordinates are
    rounded (alphap.cif gives 0.33333, 0.66667): the images then do not
    coincide exactly, and GSAS-II's |F|^2 differs from the two exact
    positions by up to ~3e-4.

    ops_xyz are CIF operator strings such as 'x-y,x,1/2+z' (all of them,
    inversion images included, as listed in the CIF)."""
    out = []
    for op in ops_xyz:
        fx = [compile(e.strip(), op, 'eval') for e in op.split(',')]
        for a in asym:
            env = {'x': a.x, 'y': a.y, 'z': a.z}
            px, py, pz = (float(eval(f, {}, env)) for f in fx)
            out.append(AtomicSite(a.species, px, py, pz,
                                  a.occupancy * multiplicity / len(ops_xyz), a.wyckoff_letter))
    return out


def atomic_form_factor(species: str, s: torch.Tensor) -> torch.Tensor:
    """Cromer-Mann form factor, f(s) = c + sum_i a_i exp(-b_i s^2), with
    s = sin(theta)/lambda (GSASIIElem.ScatFac, which takes SQ = s^2)."""
    if species not in XRAY_FF:
        raise KeyError(f"no Cromer-Mann coefficients for {species!r}; add them to XRAY_FF")
    co = XRAY_FF[species]
    a = torch.tensor(co[0:8:2], dtype=s.dtype, device=s.device)
    b = torch.tensor(co[1:8:2], dtype=s.dtype, device=s.device)
    return (a * torch.exp(-b * s.unsqueeze(-1) ** 2)).sum(dim=-1) + co[8]


def structure_factor_sq(
    hkl: torch.Tensor,
    d: torch.Tensor,
    sites: List[AtomicSite],
    b_iso: torch.Tensor,
    fprime: Optional[Dict[str, Tuple[float, float]]] = None,
) -> torch.Tensor:
    """|F(hkl)|^2 with an isotropic Debye-Waller factor and resonant terms,
    as GSASIIstrMath.StructureFactor2 forms it for powder data:

        fp  = (f0 + f') T,   fpp = f'' T,   T = occ exp(-B s^2)
        A = sum fp cos(phi) - fpp sin(phi)
        B = sum fp sin(phi) + fpp cos(phi)
        |F|^2 = A^2 + B^2

    s = 1/(2d); exp(-B s^2) is GSAS-II's Tiso = exp(-8 pi^2 U SQ).
    """
    s = 0.5 / d
    h, k, l = hkl[:, 0], hkl[:, 1], hkl[:, 2]
    dw = torch.exp(-b_iso * s**2)
    A = torch.zeros_like(d)
    B = torch.zeros_like(d)
    for site in sites:
        fp, fpp = (fprime or {}).get(site.species, (0.0, 0.0))
        t = site.occupancy * dw
        f_re = (atomic_form_factor(site.species, s) + fp) * t
        f_im = fpp * t
        phase = 2.0 * math.pi * (h * site.x + k * site.y + l * site.z)
        cp, sp = torch.cos(phase), torch.sin(phase)
        A = A + f_re * cp - f_im * sp
        B = B + f_re * sp + f_im * cp
    return A**2 + B**2


# Reflection families (built once, outside autograd)

@dataclass
class ReflectionTable:
    hkl: torch.Tensor           # (N, 3) one representative per family
    multiplicity: torch.Tensor  # (N,)  number of distinct equivalents (Friedel included)
    equivalents: torch.Tensor   # (N, M, 3) every member of the family, zero-padded
    equiv_mask: torch.Tensor    # (N, M) 1 for real members, 0 for padding


def _laue_ops(laue: str) -> np.ndarray:
    """Point-group rotations (acting on hkl rows) of the Laue class,
    including the inversion."""
    if laue in ('m3m', 'm-3m'):
        ops = []
        for perm in ((0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0)):
            for sg in product((1, -1), repeat=3):
                m = np.zeros((3, 3), int)
                for i, p in enumerate(perm):
                    m[i, p] = sg[i]
                ops.append(m)
        return np.array(ops)
    if laue in ('6/mmm',):
        # hexagonal indices (h, k, l) with i = -h-k
        r6 = np.array([[1, 1, 0], [-1, 0, 0], [0, 0, 1]])     # h,k,l -> h+k, -h, l
        mir = np.array([[0, 1, 0], [1, 0, 0], [0, 0, 1]])     # h <-> k
        ops, R = [], np.eye(3, dtype=int)
        for _ in range(6):
            ops.append(R)
            ops.append(R @ mir)
            R = R @ r6
        ops = ops + [-o for o in ops]
        return np.array(ops)
    raise ValueError(f"no operator table for Laue class {laue!r}")


def generate_reflections(
    crystal_system: str,
    nominal_a: float, nominal_b: float, nominal_c: float,
    nominal_alpha: float, nominal_beta: float, nominal_gamma: float,
    d_min: float,
    index_range: int = 8,
    d_tol: float = 1e-4,
    laue: Optional[str] = None,
) -> ReflectionTable:
    """Enumerate hkl families with d >= d_min at the nominal cell.

    With a Laue class ('m3m' or '6/mmm'), families are the orbits of the
    Laue group, exactly the equivalence GSAS-II uses (GenHKLf; multiplicity
    = number of distinct equivalents with Friedel pairs merged). Without one,
    families are grouped by d-spacing at the nominal cell. Which families end
    up in the pattern is decided in the forward pass from the current cell
    (gsas_dsp2pos_cw vs the limits), so d_min only needs to be generous.
    """
    idx = np.arange(-index_range, index_range + 1)
    H, K, L = np.meshgrid(idx, idx, idx, indexing="ij")
    hkl_all = np.stack([H.ravel(), K.ravel(), L.ravel()], axis=-1)
    hkl_all = hkl_all[~np.all(hkl_all == 0, axis=1)]

    cell = [torch.tensor(float(v)) for v in (nominal_a, nominal_b, nominal_c,
                                             nominal_alpha, nominal_beta, nominal_gamma)]
    d_all = d_spacing(crystal_system, torch.tensor(hkl_all, dtype=torch.float64),
                      *cell).numpy()
    keep = d_all >= d_min
    hkl_all, d_all = hkl_all[keep], d_all[keep]

    groups: Dict[tuple, List[int]] = {}
    if laue is not None:
        ops = _laue_ops(laue)
        for i, hh in enumerate(hkl_all):
            orbit = {tuple(int(v) for v in o @ hh) for o in ops}
            groups.setdefault(max(orbit), []).append(i)
    else:
        for i, key in enumerate(np.round(d_all / d_tol).astype(np.int64)):
            groups.setdefault((int(key),), []).append(i)

    reps, mult, members, dd = [], [], [], []
    for rows in groups.values():
        fam = hkl_all[rows]
        reps.append(fam[np.lexsort((fam[:, 2], fam[:, 1], fam[:, 0]))[-1]])
        mult.append(len(rows))
        members.append(fam)
        dd.append(d_all[rows[0]])

    reps, mult, dd = np.array(reps), np.array(mult), np.array(dd)
    order = np.lexsort((-reps[:, 2], -reps[:, 1], -reps[:, 0], -np.round(dd, 10)))
    members = [members[i] for i in order]

    M = max(len(m) for m in members)
    equiv = np.zeros((len(members), M, 3))
    mask = np.zeros((len(members), M))
    for i, m in enumerate(members):
        equiv[i, :len(m)] = m
        mask[i, :len(m)] = 1.0

    f64 = dict(dtype=torch.float64)
    return ReflectionTable(
        hkl=torch.tensor(reps[order], **f64),
        multiplicity=torch.tensor(mult[order], **f64),
        equivalents=torch.tensor(equiv, **f64),
        equiv_mask=torch.tensor(mask, **f64),
    )


# Peak widths, transcribed from GSAS-II (centidegrees)

ATELN2 = 8.0 * math.log(2.0)


def gsas_sample_sig_gam(
    two_theta_rad: torch.Tensor,
    wavelength,
    size_um: torch.Tensor,
    mustrain_raw: torch.Tensor,
    size_mx: float = 0.0,
    mustrain_mx: float = 0.0,
):
    """Sample broadening, GSASIIstrMath.GetSampleSigGam (CW, isotropic):

        Sgam = 1.8 lambda / (pi Size cos(theta))
        Mgam = 0.018 Mustrain tan(theta) / pi
        gam  = Sgam*Size;mx + Mgam*Mustrain;mx
        sig  = ((Sgam (1 - Size;mx))^2 + (Mgam (1 - Mustrain;mx))^2) / (8 ln 2)

    Size in microns, microstrain as the raw GSAS-II number; sig in
    centideg^2, gam in centideg. two_theta_rad must be the corrected
    position (GSAS-II evaluates at refl[5], after zero and displacement).
    """
    theta = two_theta_rad / 2.0
    cos_t = torch.clamp(torch.cos(theta), min=1e-8)
    Sgam = 1.8 * wavelength / (math.pi * torch.clamp(size_um, min=1e-8) * cos_t)
    Mgam = 0.018 * mustrain_raw * torch.tan(theta) / math.pi
    gam = Sgam * size_mx + Mgam * mustrain_mx
    sig = ((Sgam * (1.0 - size_mx))**2 + (Mgam * (1.0 - mustrain_mx))**2) / ATELN2
    return sig, gam, Sgam, Mgam


def gsas_refl_sig_gam_cw(
    two_theta_rad: torch.Tensor,
    U, V, W, X, Y,
    sample_sig: torch.Tensor, sample_gam: torch.Tensor,
    Z=0.0,
):
    """Total peak widths, GetReflSigGamCW (inside getPowderProfile):

        sig = max(0.001, U tan^2 + V tan + W + Ssig)       centideg^2
        gam = max(0.001, X / cos + Y tan + Sgam + Z)       centideg
    """
    theta = two_theta_rad / 2.0
    tan_t = torch.tan(theta)
    cos_t = torch.clamp(torch.cos(theta), min=1e-8)
    sig = torch.clamp(U * tan_t**2 + V * tan_t + W + sample_sig, min=0.001)
    gam = torch.clamp(X / cos_t + Y * tan_t + sample_gam + Z, min=0.001)
    return sig, gam


def sig_gam_to_fwhm_deg(sig_cdeg2: torch.Tensor, gam_cdeg: torch.Tensor):
    """GSAS-II (sig, gam) -> Gaussian and Lorentzian FWHM in degrees."""
    fwhm_g = math.sqrt(ATELN2) * torch.sqrt(torch.clamp(sig_cdeg2, min=0.0))
    return fwhm_g / 100.0, gam_cdeg / 100.0


def gsas_peak_window(pos_deg, sig_cdeg2, gam_cdeg, shl: float):
    """GSASIIpwd.getWidthsCW: the profile of a peak is only computed for
    pos - fmin <= x < pos + fmax, with

        fwhm = max(2.355 sqrt(sig)/100 + gam/100, 1e-4)        degrees
        fmin = 50 (fwhm + shl |cosd(pos)|),   fmax = 75 fwhm
    (swapped above 90 deg)."""
    fwhm = torch.clamp(2.355 * torch.sqrt(sig_cdeg2) / 100.0 + gam_cdeg / 100.0, min=1e-4)
    fmin = 50.0 * (fwhm + shl * torch.abs(torch.cos(torch.deg2rad(pos_deg))))
    fmax = 75.0 * fwhm
    hi = pos_deg > 90.0
    return torch.where(hi, fmax, fmin), torch.where(hi, fmin, fmax)


# Peak profile

def tch_fwhm_eta(fwhm_g: torch.Tensor, fwhm_l: torch.Tensor):
    """Thompson-Cox-Hastings total FWHM and Lorentzian fraction (kept for
    reference; the decoder uses gsas_psvoigt, which is the same algebra)."""
    g, l = fwhm_g, fwhm_l
    fwhm = (g**5 + 2.69269 * g**4 * l + 2.42843 * g**3 * l**2
            + 4.47163 * g**2 * l**3 + 0.07842 * g * l**4 + l**5) ** 0.2
    r = l / torch.clamp(fwhm, min=1e-12)
    eta = torch.clamp(1.36603 * r - 0.47719 * r**2 + 0.11116 * r**3, 0.0, 1.0)
    return fwhm, eta


def pseudo_voigt(x: torch.Tensor, x0: torch.Tensor,
                 fwhm: torch.Tensor, eta: torch.Tensor) -> torch.Tensor:
    """Unit-area pseudo-Voigt."""
    dx = x.unsqueeze(0) - x0.unsqueeze(1)
    w = torch.clamp(fwhm, min=1e-8).unsqueeze(1)
    ln2 = math.log(2.0)
    gauss = (2.0 * math.sqrt(ln2 / math.pi) / w) * torch.exp(-4.0 * ln2 * (dx / w)**2)
    lorentz = (2.0 / (math.pi * w)) / (1.0 + (2.0 * dx / w)**2)
    e = eta.unsqueeze(1)
    return e * lorentz + (1.0 - e) * gauss


_PI_LORENTZ = 3.1415292654      # sources/powsubs/lorentz.for uses this value for pi
_STOFW = 2.35482005
_SQ2PI = 2.506628275


def gsas_psvoigt(dx_cdeg: torch.Tensor, sig: torch.Tensor, gam: torch.Tensor) -> torch.Tensor:
    """sources/powsubs/psvoigt.for (PSVOIGT): TCH pseudo-Voigt per
    centidegree. dx in centidegrees, sig (Gaussian variance) in centideg^2,
    gam (Lorentzian FWHM) in centideg; sig and gam broadcast against dx.

        FWHM^5 = G^5 + 2.69269 G^4 L + 2.42843 G^3 L^2 + 4.47163 G^2 L^3
                 + 0.07842 G L^4 + L^5,   G = 2.35482 max(sqrt(sig), 0.001)
        eta    = 1.36603 q - 0.47719 q^2 + 0.11116 q^3,   q = L / FWHM
        f      = eta * Lorentz + (1 - eta) * Gauss
    Gauss is floored at exp(-20) of its peak and the Lorentzian uses
    pi = 3.1415292654, as in the Fortran.
    """
    g = _STOFW * torch.clamp(torch.sqrt(sig), min=0.001)
    l = gam
    fwhm = (g**5 + 2.69269 * g**4 * l + 2.42843 * g**3 * l**2
            + 4.47163 * g**2 * l**3 + 0.07842 * g * l**4 + l**5) ** 0.2
    frac = l / fwhm
    eta = 1.36603 * frac - 0.47719 * frac**2 + 0.11116 * frac**3
    tl = (2.0 * fwhm / _PI_LORENTZ) / (fwhm**2 + 4.0 * dx_cdeg**2)
    sigp = (fwhm / _STOFW) ** 2
    ex = torch.clamp(-0.5 * dx_cdeg**2 / sigp, min=-20.0)
    tg = _STOFW * torch.exp(ex) / (_SQ2PI * fwhm)
    return eta * tl + (1.0 - eta) * tg


# Gauss-Legendre tables of PSVFCJO (number of terms per table, all even)
FCJ_NTERMS = (2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30, 40, 50, 60, 70, 80,
              90, 100, 110, 120, 140, 160, 180, 200, 220, 240, 260, 280, 300, 400)


def _gauleg_f32(n: int):
    """sources/powsubs/gauleg.for in single precision (Numerical Recipes)."""
    f = np.float32
    x = np.zeros(n, f)
    w = np.zeros(n, f)
    m = (n + 1) // 2
    for i in range(1, m + 1):
        z = f(np.cos(f(3.141592654) * (f(i) - f(0.25)) / (f(n) + f(0.5))))
        z1 = f(0.0)
        while abs(z - z1) > f(3.0e-7):
            p1, p2 = f(1.0), f(0.0)
            for j in range(1, n + 1):
                p3 = p2
                p2 = p1
                p1 = f((f(2.0 * j - 1.0) * z * p2 - f(j - 1.0) * p3) / f(j))
            pp = f(f(n) * (z * p1 - p2) / (z * z - f(1.0)))
            z1 = z
            z = f(z1 - p1 / pp)
        x[i - 1] = -z
        x[n - i] = z
        w[i - 1] = f(f(2.0) / ((f(1.0) - z * z) * pp * pp))
        w[n - i] = w[i - 1]
    return x, w


def fcj_node_tables(max_terms: int):
    """Upper-half Gauss-Legendre nodes/weights for every PSVFCJO table with
    NGT <= max_terms, padded to max_terms/2 (weights 0 on padding)."""
    ngts = [n for n in FCJ_NTERMS if n <= max_terms]
    H = max(ngts) // 2
    nodes = np.zeros((len(ngts), H))
    wts = np.zeros((len(ngts), H))
    for t, n in enumerate(ngts):
        x, w = _gauleg_f32(n)
        nodes[t, :n // 2] = x[n // 2:]
        wts[t, :n // 2] = w[n // 2:]
    return (torch.tensor(ngts, dtype=torch.float64), torch.tensor(nodes, dtype=torch.float64),
            torch.tensor(wts, dtype=torch.float64))


def _f32(t):
    return t.to(torch.float32)


def _table_onehot(K: torch.Tensor, ngts: torch.Tensor) -> torch.Tensor:
    """One-hot (N, n_tab) of the first table with NGT >= K (the last table
    when K exceeds all), as the DO WHILE in PSVFCJO picks it. Written with
    comparisons and a matmul so it works under torch.vmap."""
    n = ngts.shape[0]
    idx = torch.clamp((K.unsqueeze(-1) > ngts).sum(-1), max=n - 1)
    return (idx.unsqueeze(-1) == torch.arange(n, device=K.device)).to(ngts.dtype)


def _libm32(fn, t32):
    """A float32 libm call (cosf, acosf, ...) as gfortran/glibc returns it:
    correctly rounded, i.e. the float64 result rounded to float32."""
    return fn(t32.to(torch.float64)).to(torch.float32)


def gsas_fcj_profile(x: torch.Tensor, pos_deg: torch.Tensor, sig: torch.Tensor,
                     gam: torch.Tensor, shl: float, node_tables,
                     emulate_float32: bool = True) -> torch.Tensor:
    """Finger-Cox-Jephcoat asymmetric pseudo-Voigt, sources/powsubs/psvfcjo.for
    as called by GSASIIpwd.getFCJVoigt3 (S/L = H/L = shl/2). Returns (N, M),
    per centidegree, for peaks at pos_deg (N,) on the grid x (M,) in degrees.

        2phi_min = acosd(sqrt(1 + (S/L + H/L)^2) cos 2theta)
        NGT      = smallest table with NGT >= int(300 |2theta - 2phi_min| / gam)
        delta_k  = 2phi_min + (2theta - 2phi_min) x_k      (upper-half nodes)
        F_k      = |cos 2theta| / sqrt(sin^2 2theta - sin^2 delta_k)  (cos form above 45 deg)
        G_k      = (-1 + (S/L + H/L) F_k) / cos delta_k
        profile  = sum_k w_k G_k PSVOIGT(x - delta_k) / sum_k w_k G_k

    GSAS-II evaluates this in single precision. With emulate_float32 the
    quantities that set the peak centre (2phi_min, delta_k) are computed with
    the same float32 operations, which reproduces GSAS-II to ~1e-7 of the
    peak height; in float64 the difference is GSAS-II's own rounding, up to
    ~5e-4 of the peak height (a few 1e-5 deg in the FCJ shift).
    """
    ngts, nodes_t, wts_t = node_tables
    dev = pos_deg.device
    A = shl / 2.0
    if A == 0.0:
        return gsas_psvoigt((x.unsqueeze(0) - pos_deg.unsqueeze(1)) * 100.0,
                            sig.unsqueeze(1), gam.unsqueeze(1))
    if emulate_float32:
        f = torch.float32
        c32 = lambda v: torch.tensor(v, dtype=f, device=dev)
        rpd = c32(0.017453292519943)
        p32 = _f32(pos_deg)
        T = p32 * c32(100.0)                                     # TTHETA (centideg)
        TD = c32(0.01) * T                                       # TTHETAD (deg)
        c2t = _libm32(torch.cos, TD * rpd)
        s2t = _libm32(torch.sin, TD * rpd)
        sph = c32(shl)
        a32 = sph / c32(2.0)
        apb = a32 + a32
        tmp2 = c32(1.0) + apb * apb
        tmp = torch.sqrt(tmp2) * c2t
        inside = torch.abs(tmp) <= 1.0
        emin = torch.where(inside,
                           _libm32(torch.acos, torch.clamp(tmp, -1.0, 1.0)) / rpd,
                           torch.where(tmp > 0, torch.zeros_like(tmp), torch.full_like(tmp, 180.0)))
        einfl = _libm32(torch.acos, torch.clamp(c2t, -1.0, 1.0)) / rpd
        span = torch.abs(TD - emin)
        K = torch.floor(c32(300.0) * span / _f32(gam)).to(torch.float64)
        onehot = _table_onehot(K, ngts)                          # (N, n_tab)
        xp = _f32(onehot @ nodes_t)                              # (N, H)
        wp = onehot @ wts_t
        delta = emin.unsqueeze(1) + (TD - emin).unsqueeze(1) * xp       # float32 (N, H)
        centre = (T.unsqueeze(1) - delta * c32(100.0)).to(torch.float64)
        sd = _libm32(torch.sin, delta * rpd)
        cd = _libm32(torch.cos, delta * rpd)
        big = (T > 4500.0).unsqueeze(1)
        t = torch.where(big, cd * cd - (c2t * c2t).unsqueeze(1), (s2t * s2t).unsqueeze(1) - sd * sd)
        Fk = torch.where(t > 0, torch.abs(c2t).unsqueeze(1) / torch.sqrt(torch.where(t > 0, t, torch.ones_like(t))),
                         torch.ones_like(t))
        far = torch.abs(delta - emin.unsqueeze(1)) > torch.abs(einfl - emin).unsqueeze(1)
        Gk = torch.where(far, 2.0 * a32 * Fk / cd, (-1.0 + apb * Fk) / cd).to(torch.float64)
    else:
        apb = shl
        rad = torch.deg2rad(pos_deg)
        c2t, s2t = torch.cos(rad), torch.sin(rad)
        tmp = math.sqrt(1.0 + apb * apb) * c2t
        inside = torch.abs(tmp) <= 1.0
        emin = torch.where(inside, torch.rad2deg(torch.acos(torch.clamp(tmp, -1.0, 1.0))),
                           torch.where(tmp > 0, torch.zeros_like(tmp), torch.full_like(tmp, 180.0)))
        einfl = pos_deg
        span = torch.abs(pos_deg - emin)
        K = torch.floor(300.0 * span / gam)
        onehot = _table_onehot(K, ngts)
        xp, wp = onehot @ nodes_t, onehot @ wts_t
        delta = emin.unsqueeze(1) + (pos_deg - emin).unsqueeze(1) * xp
        centre = (pos_deg.unsqueeze(1) - delta) * 100.0
        dr = torch.deg2rad(delta)
        sd, cd = torch.sin(dr), torch.cos(dr)
        big = (pos_deg > 45.0).unsqueeze(1)
        t = torch.where(big, cd * cd - (c2t * c2t).unsqueeze(1), (s2t * s2t).unsqueeze(1) - sd * sd)
        Fk = torch.where(t > 0, torch.abs(c2t).unsqueeze(1) / torch.sqrt(torch.where(t > 0, t, torch.ones_like(t))),
                         torch.ones_like(t))
        far = torch.abs(delta - emin.unsqueeze(1)) > torch.abs(einfl - emin).unsqueeze(1)
        Gk = torch.where(far, 2.0 * A * Fk / cd, (-1.0 + apb * Fk) / cd)
    wG = wp * Gk                                                 # (N, H), 0 on padding
    norm = wG.sum(-1, keepdim=True)
    dx = (x.unsqueeze(0) - pos_deg.unsqueeze(1)) * 100.0          # (N, M) centideg
    R = gsas_psvoigt(dx.unsqueeze(1) + centre.unsqueeze(-1),      # (N, H, M)
                     sig.view(-1, 1, 1), gam.view(-1, 1, 1))
    return (wG.unsqueeze(-1) * R).sum(1) / norm


def fcj_max_terms_for(two_theta_min: float, shl: float, gam_min: float, safety: float = 2.0) -> int:
    """Largest PSVFCJO table a peak can need on this grid: K is largest at
    the lowest angle and the smallest Lorentzian width. A safety factor on K
    covers smaller gam than the instrument file's; beyond the cap the
    profile uses the cap's table (documented inexactness)."""
    pos = max(two_theta_min, 0.5)
    c = math.cos(math.radians(pos)) * math.sqrt(1.0 + shl * shl)
    emin = math.degrees(math.acos(min(c, 1.0)))
    K = safety * 300.0 * abs(pos - emin) / max(gam_min, 1e-3)
    return next((n for n in FCJ_NTERMS if n >= K), FCJ_NTERMS[-1])


# Intensity corrections

def lorentz_factor_2theta(two_theta: torch.Tensor) -> torch.Tensor:
    """1 / (2 sin^2(theta) cos(theta)), radians in (``Lorenz`` in
    getPowderProfile)."""
    theta = two_theta / 2.0
    s2 = torch.clamp(torch.sin(theta)**2, min=1e-12)
    c = torch.clamp(torch.cos(theta), min=1e-12)
    return 1.0 / (2.0 * s2 * c)


def polarization_factor_2theta(two_theta: torch.Tensor, pola: float = 0.99,
                               azimuth_deg: float = 0.0) -> torch.Tensor:
    """GSASIIpwd.Polarization, radians in:
        ((1-P) cos^2(azm) + P sin^2(azm)) cos^2(2theta) + (1-P) sin^2(azm) + P cos^2(azm)
    """
    azm = math.radians(azimuth_deg)
    ca2, sa2 = math.cos(azm)**2, math.sin(azm)**2
    return (((1.0 - pola) * ca2 + pola * sa2) * torch.cos(two_theta)**2
            + (1.0 - pola) * sa2 + pola * ca2)


def march_dollase_factor(hkl: torch.Tensor, plane_normal_fn,
                         preferred_axis: torch.Tensor, r: torch.Tensor,
                         equivalents: torch.Tensor,
                         equiv_mask: torch.Tensor) -> torch.Tensor:
    """March-Dollase texture correction per family, GSASIIstrMath.GetPrefOri:
        A = 1 / sqrt((r cos P)^2 + sin^2 P / r),  POcorr = mean over equivalents of A^3
    """
    N, M, _ = equivalents.shape
    if hkl.shape[0] != N:
        raise ValueError(f"{hkl.shape[0]} families but {N} rows of equivalents")
    cos_p = torch.clamp(plane_normal_fn(equivalents.reshape(N * M, 3)) @ preferred_axis,
                        -1.0, 1.0).reshape(N, M)
    A3 = (r**2 * cos_p**2 + (1.0 - cos_p**2) / r) ** (-1.5)
    return (A3 * equiv_mask).sum(dim=1) / torch.clamp(equiv_mask.sum(dim=1), min=1.0)


# Cylindrical spherical-harmonics texture (GSAS-II 'SH' preferred orientation)

# Bunge's cubic coefficients B(l, mu) for [001] || Z, GSASIIlattice.BOH (even l)
BOH = {
    4: [[0.30469720, 0.36418281]],
    6: [[-0.14104740, 0.52775103]],
    8: [[0.28646862, 0.21545346, 0.32826995]],
    10: [[-0.16413497, 0.33078546, 0.39371345]],
    12: [[0.26141975, 0.27266871, 0.03277460, 0.32589402],
         [0.09298802, -0.23773812, 0.49446631, 0.0]],
}
RSQ2PI = 1.0 / math.sqrt(2.0 * math.pi)
SQ2 = math.sqrt(2.0)


def _odf_chk(laue: str, L: int, M: int) -> bool:
    """GSASIIlattice.OdfChk for the Laue classes used here."""
    if L % 2 or abs(M) > L:
        return False
    if laue == '0':
        return M == 0
    if laue == '6/mmm':
        return abs(M) % 6 == 0 and M >= 0
    if laue in ('m3m', 'm3'):
        if M > 0:
            return M <= (L // 12 if L % 12 == 2 else L // 12 + 1)
        return False
    raise ValueError(f"Laue class {laue!r} not supported")


def sh_coeff_names(laue: str, order: int) -> List[Tuple[int, int]]:
    """GSASIIlattice.GenSHCoeffT(laue, '0', order, False): the (L, N) terms of
    cylindrical-sample-symmetry SH preferred orientation, e.g. m3m order 8 ->
    C(4,1), C(6,1), C(8,1); 6/mmm order 4 -> C(2,0), C(4,0)."""
    out = []
    for L in range(2, order + 1, 2):
        for n in range(-L, L + 1):
            if _odf_chk(laue, L, n):
                out.append((L, n))
    return out


def _lnfact(n: int) -> float:
    return math.lgamma(n + 1.0)


def _qlmn(L: int, M: int, N: int) -> float:
    """sources/texturesubs/qlmn.for (non-negative m, n)."""
    M, N = abs(M), abs(N)
    if N > M:
        M, N = N, M
    temp = 0.5 * (_lnfact(L + N) + _lnfact(L + M) + _lnfact(L - M) + _lnfact(L - N))
    s = 0.0
    for i in range(0, L - N + 1):
        if L - M - i >= 0 and M + N + i >= 0:
            t = math.exp(temp - _lnfact(i) - _lnfact(L - M - i) - _lnfact(L - N - i) - _lnfact(M + N + i))
            s += -t if i % 2 else t
    q = s / 2.0 ** L
    return -q if (L - M - N) % 2 else q


def _aplms(L: int, M: int, S: int) -> float:
    """sources/texturesubs/aplms.for, even M."""
    if M % 2:
        raise ValueError("only even M is needed for cylindrical SH texture")
    ap = math.sqrt((2.0 * L + 1.0) / 2.0) * _qlmn(L, M, S) * _qlmn(L, 0, S)
    ap = ap if S == 0 else 2.0 * ap
    if M % 4 == 2:
        ap = -ap
    return 0.0 if abs(ap) < 1e-6 else ap


def plm_psi(L: int, M: int, psi_deg: torch.Tensor) -> torch.Tensor:
    """sources/texturesubs/plmpsi.for, even M:
        P(L, M, psi) = sum_{S = 0, 2, .., L} A'(L, M, S) cos(S psi)"""
    out = torch.zeros_like(psi_deg)
    rad = torch.deg2rad(psi_deg)
    for S in range(0, L + 1, 2):
        ap = _aplms(L, M, S)
        if ap:
            out = out + ap * torch.cos(S * rad)
    return out


def _acos_deg_safe(x: torch.Tensor) -> torch.Tensor:
    """acosd(clamp(x, -1, 1)) with a finite gradient everywhere.

    Same values as the clamped acos (0 or 180 deg where |x| >= 1), but acos is
    never evaluated at |x| = 1, where its slope is infinite: in some PyTorch
    versions (2.1) the backward pass there returns 0 * inf = NaN even when the
    incoming gradient is zero. Reflections along the reciprocal c axis, e.g.
    alpha (002) and (004), sit exactly on that point."""
    pole = torch.abs(x) >= 1.0
    inner = torch.where(pole, torch.zeros_like(x), x)
    at_pole = torch.where(x > 0, torch.zeros_like(x), torch.full_like(x, 180.0))
    return torch.where(pole, at_pole, torch.rad2deg(torch.acos(inner)))


def crs_ang(hkl: torch.Tensor, laue: str, recip_metric: torch.Tensor):
    """GSASIIlattice.CrsAng: polar angle phi of H from the reciprocal c axis,
    and azimuth beta, in degrees, for the m3m and 6/mmm conventions.
    recip_metric is G (3x3, reciprocal metric tensor)."""
    GH = hkl @ recip_metric                                   # (N, 3)
    DH = (GH * hkl).sum(-1)
    DHR = GH[:, 2] / torch.sqrt(recip_metric[2, 2] * DH)
    phi = _acos_deg_safe(DHR)
    h, k = hkl[:, 0], hkl[:, 1]
    if laue in ('m3m', 'm3'):
        beta = torch.rad2deg(torch.atan2(k, h))
    elif laue in ('6/mmm', '6/m'):
        beta = torch.rad2deg(torch.atan2(h + 2.0 * k, 1.732050807569 * h))
    else:
        raise ValueError(f"Laue class {laue!r} not supported")
    return phi, beta


def sam_ang_psi(theta_deg: torch.Tensor, phi_g: float = 0.0, chi_g: float = 0.0,
                omega_g: float = 0.0, azimuth_deg: float = 0.0) -> torch.Tensor:
    """GSASIIlattice.SamAng, psi only, for Debye-Scherrer (IFCoup False) and
    zero sample-angle offsets: psi = acosd(BC1). With all goniometer angles
    and the azimuth zero, psi = theta."""
    d = math.radians
    GSo, GCo = math.sin(d(omega_g)), math.cos(d(omega_g))
    GSa, GCa = math.sin(d(azimuth_deg)), math.cos(d(azimuth_deg))
    GSc, GCc = math.sin(d(chi_g)), math.cos(d(chi_g))
    GSp, GCp = math.sin(d(phi_g)), math.cos(d(phi_g))
    rt = torch.deg2rad(theta_deg)
    GST, GCT = torch.sin(rt), torch.cos(rt)
    AT = -GST * GCo + GCT * GCa * GSo
    BT = GST * GSo + GCT * GCa * GCo
    CT = -GCT * GSa * GSc
    BC1 = -AT * GSp + (CT + BT * GCc) * GCp
    return _acos_deg_safe(BC1)


def sh_po_factor(hkl: torch.Tensor, laue: str, recip_metric: torch.Tensor,
                 pos_deg: torch.Tensor, terms: List[Tuple[int, int]],
                 coeffs: Sequence[torch.Tensor], goniometer=(0.0, 0.0, 0.0, 0.0)) -> torch.Tensor:
    """GSASIIstrMath.SHPOcal (cylindrical SH preferred orientation):

        POcorr = 1 + sum_(L,N) C(L,N) Lnorm(L) Kcl(L, N, phi, beta) Ksl(L, 0, psi)
        Lnorm  = 4 pi / (2L + 1)
        Kcl    = m3m:   sum_{j = 0,4,..} BOH[L][N-1][j/4] P(L, j, phi) cosd(j beta)
                 6/mmm: P(L, N, phi) RSQ2PI (SQ2 if N) cosd(N beta)
        Ksl    = P(L, 0, psi) RSQ2PI,  psi from SamAng at theta = pos/2

    goniometer = (Phi, Chi, Omega, Azimuth) of the histogram.
    """
    phi, beta = crs_ang(hkl, laue, recip_metric)
    psi = sam_ang_psi(pos_deg / 2.0, *goniometer)
    out = torch.ones_like(pos_deg)
    for (L, N), C in zip(terms, coeffs):
        if laue in ('m3m', 'm3'):
            kcl = torch.zeros_like(phi)
            for j in range(0, L + 1, 4):
                b = BOH[L][N - 1][j // 4]
                if b:
                    kcl = kcl + b * plm_psi(L, j, phi) * torch.cos(torch.deg2rad(j * beta))
        else:
            kcl = plm_psi(L, N, phi) * RSQ2PI * (SQ2 if N else 1.0) * torch.cos(torch.deg2rad(N * beta))
        ksl = plm_psi(L, 0, psi) * RSQ2PI
        out = out + C * (4.0 * math.pi / (2.0 * L + 1.0)) * kcl * ksl
    return out


# Background

def chebyshev_basis(x: torch.Tensor, n: int) -> torch.Tensor:
    """(n, M) Chebyshev polynomials of the first kind over the grid x, mapped
    from its first to last point onto [-1, 1] (GSAS-II 'chebyschev-1':
    cos(i arccos(-1 + 2 (x - x0)/(x[-1] - x0))))."""
    t = 2.0 * (x - x[0]) / (x[-1] - x[0]) - 1.0
    T = [torch.ones_like(t), t]
    for _ in range(2, n):
        T.append(2.0 * t * T[-1] - T[-2])
    return torch.stack(T[:n], dim=0)


def chebyshev_background(x: torch.Tensor, coeffs: torch.Tensor) -> torch.Tensor:
    """GSAS-II 'chebyschev-1' background (GSASIIpwd.getBackground), not
    clipped."""
    return (coeffs.unsqueeze(-1) * chebyshev_basis(x, coeffs.shape[0])).sum(0)