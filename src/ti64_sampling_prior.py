#!/usr/bin/env python3
"""
ti64_sampling_prior.py -- label-free sampling prior for the Ti-6Al-4V / 316L corpus.

DESIGN RULE
    Sample the way someone starting a NEW in-situ experiment would, before
    any Rietveld refinement exists. Every range below comes from one of:
      [PHYS] textbook physics (Bragg, Debye, lever rule, thermal expansion)
      [LIT]  handbook / literature values for 316L and Ti-6Al-4V
      [CAL]  the experiment's own instrument calibration (instprm, poni)
      [PLAN] the experimental plan (furnace temperature range)
      [RAW]  statistics of RAW, UNREFINED patterns (background shape only)
      [OBS]  an observability argument (the parameter cannot be seen)
    NOTHING comes from refined labels. Refined labels are used only AFTER
    the corpus is frozen, as a reported coverage diagnostic
    (coverage_report() below).

    [LIT] values are deliberately given as WIDE intervals, so the corpus does
    not depend on any single literature number being exact. Literature
    citations for each [LIT] interval are documented inline in PRIOR below.

STRUCTURE: a two-branch mixture
    coupled (p = 0.7)      one sample temperature T drives everything that
                           physically depends on it: thermal expansion of all
                           three phases, the alpha -> beta transformation,
                           V partitioning into beta (lever rule), and
                           Debye-Waller growth. Realistic correlations.
    independent (p = 0.3)  every quantity drawn separately from a wide box
                           (the envelope of the coupled branch). Covers what
                           the coupled model assumes away: non-equilibrium
                           phase fractions on fast heating / cooling,
                           retained beta, a container not at sample
                           temperature, composition off-spec.

    Neither branch uses real data. The mixture weight is a modelling choice
    to state in the paper, not a fitted number.

FORWARD-MODEL ALIGNMENT (native 2-theta, GSAS-II exactness)
    * Instrument fixed at the CeO2 calibration of the pyFAI integration
      (instrument_ceo2_pyfai.instprm) [CAL]: U V W X Y, SH/L 0.002, Lam 0.1839.
      No Caglioti multipliers, no wavelength jitter (CeO2: lambda within 0.023 %).
    * Texture: GSAS-II cylindrical spherical harmonics, the reference
      refinements' model (order 8 steel, 4 alpha, 4 beta) [PHYS]. Coefficients
      are drawn uniformly in a box and pulled toward zero just enough that the
      pole density stays >= sh_min_pole_density for every crystal and sample
      direction (positivity of the pole figure).
    * Crystallite size is sampled (log-uniform, Lorentzian LGmix 1) [PHYS]:
      with the CeO2 instrument the real patterns need an angle-independent
      Lorentzian term; microstrain stays Gaussian (LGmix 0).
    * Sample displacement is NOT sampled [OBS]: along the beam it is a uniform
      2-theta scale, degenerate with the lattice parameters of all phases, so
      it cannot be told apart in one pattern. It is a per-run frozen
      calibration (as in the reference refinements), applied outside the
      encoder; the decoder has displace_x / displace_y for that step.

Run  python src/ti64_sampling_prior.py  for a sample summary; pass a real label CSV to
coverage_report() after the corpus is frozen.
"""

from __future__ import annotations

import numpy as np

# Sampling specification (all bounds sourced from literature, physics, or calibration)
PRIOR = dict(
    p_coupled=0.7,

    # experiment plan
    T_C=(20.0, 1150.0),                     # [PLAN] furnace program span

    # 316L container
    steel_a_RT=(3.585, 3.615),              # [LIT] li-2016: 3.60 A (first principles),
                                            #  +/- 0.4 % for first-principles accuracy
    steel_cte=(16.0e-6, 19.0e-6),           # [LIT] matweb-316: 16.0 (0-100 C), 16.2 (0-315 C),
                                            #  17.5 (0-540 C); upper bound extrapolates that
                                            #  trend to the 1150 C plan (MatWeb stops at 540 C)
    steel_scale_frac=(0.05, 0.90),          # [PHYS] beam path through the wall is
                                            # geometry-dependent: unknown -> wide

    # alpha / alpha' Ti-6Al-4V
    alpha_a_RT=(2.920, 2.940),              # [LIT] swarnakar-2011: a = 2.93 A for Ti-6Al-4V at RT
    alpha_c_RT=(4.660, 4.680),              # [LIT] swarnakar-2011: c = 4.67 A (both quoted to
                                            #  2 decimals -> +/- 0.01 window)
    alpha_cte_a=(9.2e-6, 11.0e-6),          # [LIT] spreadborough-1959: 9.55 (0-600 C); window
                                            #  spans the literature compiled in lim-2021 Tab. 1
                                            #  (touloukian-1975 9.23 .. berry-1953 11.03)
    alpha_cte_c=(9.6e-6, 13.4e-6),          # [LIT] spreadborough-1959: 10.65 (0-600 C); window
                                            #  touloukian-1975 9.57 .. berry-1953 13.37.
                                            #  pawar-1968 (5.6) is NOT used: measured <= 155 C,
                                            #  and alpha_c > alpha_a at high T (lim-2021).

    # beta Ti-6Al-4V: Vegard between two cited endpoints + expansion
    # a_beta(20 C, x_V) = a_pure + (a_Vrich - a_pure) * x_V / xV_Vrich
    beta_a_pure_RT=(3.270, 3.285),          # [LIT] pure beta-Ti 3.31 A at 900 C (senkov-2001),
                                            #  back-extrapolated with the beta CTE range below
    beta_a_Vrich_RT=(3.190, 3.210),         # [LIT] swarnakar-2011: beta a = 3.20 A at RT
    xV_Vrich=16.0,                          # [LIT] elmer-2005: V in beta reaches ~16 wt% at RT
    beta_cte=(9.3e-6, 13.8e-6),             # [LIT] brown-2021 (9.3); senkov-2001 (13.8, 900-1000 C)
    xV_bulk=(3.5, 4.5),                     # [LIT] ASTM F2924 / B348 V spec, wt%
    xV_alpha=(0.5, 2.0),                    # [LIT] elmer-2005: ~1 wt% V in alpha

    # alpha -> beta transformation (Ti-6Al-4V fraction only)
    # f_beta(T) = f0 + (1 - f0) * sigmoid((T - T50) / w)
    beta_f0=(0.0, 0.10),                    # [LIT] as-built L-PBF single-phase hcp
                                            #  (brown-2021); EBAM <= 5 % beta
    beta_T50=(820.0, 980.0),                # [LIT] onset ~640 C in L-PBF, transus 1008 C
    beta_w=(30.0, 100.0),                   #  (brown-2021); width also absorbs heating-rate
                                            #  shifts of the dissolution range

    # sample broadening
    size_um=(0.03, 3.0),                    # [PHYS] log-uniform, Lorentzian (LGmix 1): 3 um
                                            # adds 0.035 cdeg (7 % of the instrument's X),
                                            # 30 nm adds 3.5 cdeg
    size_lgmix=1.0,                         # GSAS-II Size LGmix (Lorentzian)
    mustrain_lgmix=0.0,                     # GSAS-II Mustrain LGmix (Gaussian), as the
                                            # reference refinements
    mustrain=(1000.0, 40000.0),             # [PHYS] GSAS units, log-uniform: from the
                                            # instrument resolution floor (~0.1 %) to
                                            # severe deformation (4 %)

    # Debye-Waller: Debye model incl. zero point, + static term
    debye_T_Ti=(400.0, 440.0),              # [LIT] kittel-2005: Ti 420 K, +/- 20 K
    debye_T_Fe=(430.0, 490.0),              # [LIT] kittel-2005: Fe 470 K (bcc); fcc 316L assumed
                                            #  similar, widened downward
    uiso_static=(0.0, 0.005),               # [PHYS] static displacements (defects, solute,
                                            # residual strain), A^2; no literature value
    uiso_box=(0.003, 0.050),                # [PHYS] envelope for the independent branch

    # texture: cylindrical spherical harmonics (GSAS-II SHPOcal)
    sh_orders=(8, 4, 4),                    # steel, alpha, beta: the reference model
    sh_min_pole_density=0.05,               # [PHYS] pole density >= 5 % of random on the 3-deg
                                            #  sampling grid (~0.0484 min on a 1-deg grid for order 8;
                                            #  strictly > 0 everywhere)
    sh_box_fraction=1.0,                    # box half-width = this x the one-term positivity
                                            # limit (1 - min) / max|Lnorm Kcl Ksl|

    # instrument
    wavelength_cal=0.1839,                  # [CAL] CeO2 (NIST SRM 674b) on the pyFAI axis:
    wavelength_rel_unc=0.0,                 #  lambda_eff within 0.023 % -> fixed
    instprm='instrument_ceo2_pyfai.instprm',  # [CAL] fixed instrument profile
    displace_y_um=0.0,                      # [OBS] fixed: per-run calibration, see docstring
    zero_shift=(-0.02, 0.02),               # [CAL] residual after detector calibration,
                                            # degrees. Kept tight on purpose: at 2theta ~6
                                            # deg, zero shift is nearly degenerate with
                                            # lattice parameter.

    # background (Chebyshev, fractions of DC)
    # [RAW] from check_bkg_prior.py (data/reference/background_ranges_2theta.json):
    # 7-term Chebyshev fits to the re-integrated patterns after subtracting Bragg
    # peaks evaluated at the reference parameters, [p0.5, p99.5] widened 10 %
    # (bkg_frac rounded from [0.02889, 0.4893] to [0.02, 0.50]). Neither evaluation
    # nor test-time adaptation uses the encoder's background predictions (scale +
    # 7 Chebyshev terms are solved analytically by weighted least squares).
    bkg_frac=(0.02, 0.5),
    bkg_c=((-0.2543, -0.08111), (-0.1784, 0.09451), (-0.125, 0.1257), (-0.07735, 0.178), (-0.1337, 0.1181), (-0.09735, 0.05568)),

    scale_factor=(100.0, 10000.0),          # irrelevant after max-normalisation
)

# Envelope boxes for the independent branch, derived from the coupled
# model's extremes over T_C -- NOT from data.
def _envelope(P=PRIOR):
    dT = P['T_C'][1] - 20.0
    return dict(
        steel_a=(P['steel_a_RT'][0], P['steel_a_RT'][1] * (1 + P['steel_cte'][1] * dT)),
        alpha_a=(P['alpha_a_RT'][0], P['alpha_a_RT'][1] * (1 + P['alpha_cte_a'][1] * dT)),
        alpha_c=(P['alpha_c_RT'][0], P['alpha_c_RT'][1] * (1 + P['alpha_cte_c'][1] * dT)),
        beta_a=(P['beta_a_Vrich_RT'][0],
                _beta_a_RT(P['beta_a_pure_RT'][1], P['beta_a_Vrich_RT'][1], P['xV_bulk'][0], P)
                * (1 + P['beta_cte'][1] * dT)),
    )


def _beta_a_RT(a_pure, a_rich, x_v, P=PRIOR):
    """Vegard interpolation between pure beta-Ti and V-rich retained beta."""
    return a_pure + (a_rich - a_pure) * x_v / P['xV_Vrich']


_H, _KB, _AMU = 6.62607015e-34, 1.380649e-23, 1.66053907e-27


def debye_uiso(T_K, theta, mass_amu):
    """Isotropic mean-square displacement (A^2) from the Debye model,
    including zero-point motion:
        B = 6 h^2 T / (m k theta^2) * [phi(x) + x/4],  x = theta/T,
        phi(x) = (1/x) int_0^x t/(e^t - 1) dt,         U = B / (8 pi^2)
    """
    x = theta / T_K
    t = np.linspace(1e-6, x, 400)
    _trap = getattr(np, "trapezoid", None) or np.trapz   # numpy 2 renamed trapz
    phi = _trap(t / np.expm1(t), t) / x
    B = 6 * _H**2 * T_K / (mass_amu * _AMU * _KB * theta**2) * (phi + x / 4) * 1e20
    return B / (8 * np.pi**2)


N_DIMS = 48   # unit-cube dimensions consumed per sample (fixed, for LHS)


def _u(lo_hi, u):
    lo, hi = lo_hi
    return lo + u * (hi - lo)


def _logu(lo_hi, u):
    lo, hi = lo_hi
    return lo * (hi / lo) ** u


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def sample_params(u: np.ndarray, P: dict = PRIOR) -> dict:
    """Map ONE unit vector u (len N_DIMS) to a simulator parameter dict.

    Pure function of u and PRIOR: the same LHS row always yields the same
    pattern parameters, on any shard.
    """
    assert u.shape[0] >= N_DIMS
    it = iter(range(N_DIMS))
    nxt = lambda: float(u[next(it)])

    coupled = nxt() < P['p_coupled']
    T = _u(P['T_C'], nxt())
    dT = T - 20.0
    env = _envelope(P)

    # draws shared across branches (fixed consumption order for LHS)
    u_steel_a0, u_steel_cte = nxt(), nxt()
    u_aa0, u_ac0, u_cte_a, u_cte_c = nxt(), nxt(), nxt(), nxt()
    u_aTi, u_kV, u_cte_b, u_xvb, u_xva = nxt(), nxt(), nxt(), nxt(), nxt()
    u_f0, u_T50, u_w = nxt(), nxt(), nxt()
    u_ua, u_ub, u_us = nxt(), nxt(), nxt()
    u_ind = [nxt() for _ in range(6)]      # independent-branch boxes
    u_fsteel, u_split = nxt(), nxt()

    if coupled:
        steel_a = _u(P['steel_a_RT'], u_steel_a0) * (1 + _u(P['steel_cte'], u_steel_cte) * dT)
        alpha_a = _u(P['alpha_a_RT'], u_aa0) * (1 + _u(P['alpha_cte_a'], u_cte_a) * dT)
        alpha_c = _u(P['alpha_c_RT'], u_ac0) * (1 + _u(P['alpha_cte_c'], u_cte_c) * dT)

        f0, T50, w = _u(P['beta_f0'], u_f0), _u(P['beta_T50'], u_T50), _u(P['beta_w'], u_w)
        f_beta_ti = f0 + (1.0 - f0) * _sigmoid((T - T50) / w)

        # Lever rule for V: bulk = f*x_beta + (1-f)*x_alpha
        xb, xa = _u(P['xV_bulk'], u_xvb), _u(P['xV_alpha'], u_xva)
        x_beta = (xb - (1.0 - f_beta_ti) * xa) / max(f_beta_ti, 1e-3)
        x_beta = float(np.clip(x_beta, xb, P['xV_Vrich']))
        a_rt = _beta_a_RT(_u(P['beta_a_pure_RT'], u_aTi), _u(P['beta_a_Vrich_RT'], u_kV),
                          x_beta, P)
        beta_a = a_rt * (1 + _u(P['beta_cte'], u_cte_b) * dT)

        TK = T + 273.15
        th_ti = _u(P['debye_T_Ti'], u_ua)
        th_fe = _u(P['debye_T_Fe'], u_us)
        uiso = {'alpha': debye_uiso(TK, th_ti, 47.87) + _u(P['uiso_static'], u_ind[5]),
                'beta': debye_uiso(TK, th_ti, 47.87) + _u(P['uiso_static'], u_ub),
                'steel': debye_uiso(TK, th_fe, 55.85) + _u(P['uiso_static'], u_split)}
    else:
        steel_a = _u(env['steel_a'], u_ind[0])
        alpha_a = _u(env['alpha_a'], u_ind[1])
        alpha_c = _u(env['alpha_c'], u_ind[2])
        beta_a = _u(env['beta_a'], u_ind[3])
        f_beta_ti = u_ind[4]
        uiso = {p: _logu(P['uiso_box'], uu)
                for p, uu in (('alpha', u_ua), ('beta', u_ub), ('steel', u_us))}
        x_beta = float('nan')

    uiso = {k: float(np.clip(v, *P['uiso_box'])) for k, v in uiso.items()}

    f_steel = _u(P['steel_scale_frac'], u_fsteel)
    f_ti = 1.0 - f_steel
    f_alpha = max(f_ti * (1.0 - f_beta_ti), 1e-6)
    f_beta = max(f_ti * f_beta_ti, 1e-6)
    f_tot = f_steel + f_alpha + f_beta             # == 1 unless a floor applied

    params = {
        'prior_branch': 'coupled' if coupled else 'independent',
        'prior_T_C': float(T),
        'prior_xV_beta': x_beta,
        # GSAS-II phase Scales, summing to exactly 1 (the KG's phaseScaleFraction)
        'phase_frac_steel': f_steel / f_tot,
        'phase_frac_alpha': f_alpha / f_tot,
        'phase_frac_beta': f_beta / f_tot,
        'lat_a_steel': float(steel_a),
        'lat_a_alpha': float(alpha_a),
        'lat_c_alpha': float(alpha_c),
        'lat_a_beta': float(beta_a),
        'uiso_steel': uiso['steel'], 'uiso_alpha': uiso['alpha'], 'uiso_beta': uiso['beta'],
    }

    for p in ('steel', 'alpha', 'beta'):
        params[f'strain_{p}'] = _logu(P['mustrain'], nxt())
    for p in ('steel', 'alpha', 'beta'):
        params[f'size_{p}'] = _logu(P['size_um'], nxt())
    for p, coeffs in sample_sh_texture([nxt() for _ in range(N_SH)], P).items():
        params.update(coeffs)

    params['wavelength'] = float(P['wavelength_cal'])
    params['displace_x'] = 0.0
    params['displace_y'] = float(P['displace_y_um'])
    params['zero_shift'] = _u(P['zero_shift'], nxt())
    params['bkg_frac'] = _logu(P['bkg_frac'], nxt())
    for ci, rng_ in enumerate(P['bkg_c'], start=1):
        params[f'bkg_c{ci}_frac'] = _u(rng_, nxt())
    params['scale_factor'] = _logu(P['scale_factor'], nxt())
    params['source_row_index'] = -1               # no real row, ever
    return params


def wavelength_bounds(P: dict = PRIOR):
    lam = P['wavelength_cal']
    return lam * (1 - P['wavelength_rel_unc']), lam * (1 + P['wavelength_rel_unc'])


# Cylindrical spherical-harmonics texture (NumPy; matches symbolic_xrd_decoder.py / GSAS-II)
# Same functions as symbolic_xrd_decoder.py / GSAS-II (GenSHCoeffT, PLMPSI,
# GetKcl, GetKsl). Used here only to keep the sampled textures physical.
_LAUE = {'steel': 'm3m', 'alpha': '6/mmm', 'beta': 'm3m'}
_BOH = {4: [[0.30469720, 0.36418281]], 6: [[-0.14104740, 0.52775103]],
        8: [[0.28646862, 0.21545346, 0.32826995]],
        10: [[-0.16413497, 0.33078546, 0.39371345]],
        12: [[0.26141975, 0.27266871, 0.03277460, 0.32589402],
             [0.09298802, -0.23773812, 0.49446631, 0.0]]}


def sh_terms(laue, order):
    out = []
    for L in range(2, order + 1, 2):
        for n in range(-L, L + 1):
            if laue == '6/mmm':
                ok = n % 6 == 0 and n >= 0
            else:
                ok = n > 0 and n <= (L // 12 if L % 12 == 2 else L // 12 + 1)
            if ok:
                out.append((L, n))
    return out


def _qlmn(L, M, N):
    from math import lgamma, exp
    M, N = abs(M), abs(N)
    if N > M:
        M, N = N, M
    lf = lambda n: lgamma(n + 1.0)
    temp = 0.5 * (lf(L + N) + lf(L + M) + lf(L - M) + lf(L - N))
    s = 0.0
    for i in range(0, L - N + 1):
        if L - M - i >= 0:
            t = exp(temp - lf(i) - lf(L - M - i) - lf(L - N - i) - lf(M + N + i))
            s += -t if i % 2 else t
    q = s / 2.0 ** L
    return -q if (L - M - N) % 2 else q


def _plm(L, M, psi_deg):
    out = np.zeros_like(psi_deg, dtype=float)
    for S in range(0, L + 1, 2):
        ap = np.sqrt((2.0 * L + 1.0) / 2.0) * _qlmn(L, M, S) * _qlmn(L, 0, S) * (1.0 if S == 0 else 2.0)
        ap = -ap if M % 4 == 2 else ap
        if abs(ap) >= 1e-6:
            out = out + ap * np.cos(np.radians(S * psi_deg))
    return out


def _sh_basis(laue, terms, phi, beta, psi):
    """(n_terms, n_dir * n_psi): Lnorm Kcl(phi, beta) Ksl(psi), the pole
    density of crystal direction (phi, beta) at sample angle psi per unit
    coefficient (GSASIIstrMath.SHPOcal)."""
    rsq2pi = 1.0 / np.sqrt(2.0 * np.pi)
    rows = []
    for L, N in terms:
        if laue == 'm3m':
            kcl = sum(b * _plm(L, j, phi) * np.cos(np.radians(j * beta))
                      for j, b in zip(range(0, L + 1, 4), _BOH[L][N - 1]) if b)
        else:
            kcl = _plm(L, N, phi) * rsq2pi * (np.sqrt(2.0) if N else 1.0) * np.cos(np.radians(N * beta))
        ksl = _plm(L, 0, psi) * rsq2pi
        rows.append((4.0 * np.pi / (2 * L + 1)) * np.outer(kcl, ksl).ravel())
    return np.array(rows)


_SH_CACHE = {}


def _sh_setup(P):
    key = (tuple(P['sh_orders']), P['sh_min_pole_density'], P['sh_box_fraction'])
    if key not in _SH_CACHE:
        psi = np.arange(0.0, 90.01, 3.0)
        setup = {}
        for p, order in zip(('steel', 'alpha', 'beta'), P['sh_orders']):
            laue = _LAUE[p]
            terms = sh_terms(laue, order)
            ph, be = np.meshgrid(np.arange(0.0, 90.01, 3.0),
                                 np.arange(0.0, (45.01 if laue == 'm3m' else 30.01), 3.0), indexing='ij')
            Bm = _sh_basis(laue, terms, ph.ravel(), be.ravel(), psi)
            cmax = P['sh_box_fraction'] * (1.0 - P['sh_min_pole_density']) / np.abs(Bm).max(axis=1)
            setup[p] = (terms, Bm, cmax)
        _SH_CACHE[key] = setup
    return _SH_CACHE[key]


N_SH = sum(len(sh_terms(_LAUE[p], o)) for p, o in zip(('steel', 'alpha', 'beta'), PRIOR['sh_orders']))


def sample_sh_texture(u, P: dict = PRIOR):
    """u: N_SH unit numbers -> {phase: {'sh_{phase}_C(L,N)': value}}.
    Uniform in the box, then scaled toward zero (if needed) so that the pole
    density is >= sh_min_pole_density at every direction of the grid."""
    setup = _sh_setup(P)
    out, i = {}, 0
    for p in ('steel', 'alpha', 'beta'):
        terms, Bm, cmax = setup[p]
        c = (2.0 * np.asarray(u[i:i + len(terms)]) - 1.0) * cmax
        i += len(terms)
        m = float((c @ Bm).min())
        floor = P['sh_min_pole_density']
        if 1.0 + m < floor:
            c = c * (1.0 - floor) / (-m)
        out[p] = {f'sh_{p}_C({L},{N})': float(v) for (L, N), v in zip(terms, c)}
    return out


# Diagnostics
def summarise(param_sets):
    import pandas as pd
    df = pd.DataFrame(param_sets)
    s = df['phase_frac_steel'] + df['phase_frac_alpha'] + df['phase_frac_beta']
    df['sf_steel'] = df['phase_frac_steel'] / s
    df['sf_beta'] = df['phase_frac_beta'] / s
    cols = ['prior_T_C', 'lat_a_steel', 'lat_a_alpha', 'lat_c_alpha', 'lat_a_beta',
            'sf_steel', 'sf_beta', 'strain_alpha', 'size_alpha', 'uiso_alpha',
            'sh_steel_C(4,1)', 'sh_alpha_C(2,0)', 'sh_beta_C(4,1)', 'zero_shift']
    print(df[cols].describe(percentiles=[0.01, 0.5, 0.99]).T.round(5).to_string())
    print('\nbranch:', df['prior_branch'].value_counts().to_dict())
    return df


def coverage_report(param_sets, label_csv):
    """POST-HOC ONLY. Run after the corpus is frozen; report in the paper.

    For each refined real label, where does it fall in the simulated
    distribution? Fraction outside [p0.5, p99.5] is the headline number.
    Changing PRIOR in response to this defeats the purpose -- if coverage
    is poor, fix it from physics/literature and say so.
    """
    import pandas as pd
    sim = pd.DataFrame(param_sets)
    s = sim[['phase_frac_steel', 'phase_frac_alpha', 'phase_frac_beta']].sum(1)
    real = pd.read_csv(label_csv)
    pairs = [('lat_a_steel', 'a_0', None), ('lat_a_alpha', 'a_1', None),
             ('lat_c_alpha', 'c_1', None), ('lat_a_beta', 'a_2', 'WgtFrac_2'),
             ('sf_steel', 'ScaleFrac_0', None), ('sf_beta', 'ScaleFrac_2', None)]
    sim['sf_steel'] = sim['phase_frac_steel'] / s
    sim['sf_beta'] = sim['phase_frac_beta'] / s
    rows = []
    for sk, rk, gate in pairs:
        if rk not in real:
            continue
        r = real[rk]
        if gate and gate in real:
            r = r[real[gate] > 0.05]
        r = r.dropna()
        lo, hi = np.percentile(sim[sk], [0.5, 99.5])
        rows.append(dict(param=sk, real_min=r.min(), real_max=r.max(),
                         sim_p0_5=lo, sim_p99_5=hi,
                         frac_real_outside=float(((r < lo) | (r > hi)).mean())))
    out = pd.DataFrame(rows)
    print(out.round(4).to_string(index=False))
    return out


if __name__ == '__main__':
    import sys
    from itertools import islice
    n = 20000
    rng = np.random.default_rng(42)
    U = np.zeros((n, N_DIMS))
    for d in range(N_DIMS):                      # LHS, same as the simulator
        U[:, d] = (rng.permutation(n) + rng.random(n)) / n
    ps = [sample_params(U[i]) for i in range(n)]
    summarise(ps)
    if len(sys.argv) > 1:
        print('\nPOST-HOC coverage vs refined labels (diagnostic only):')
        coverage_report(ps, sys.argv[1])