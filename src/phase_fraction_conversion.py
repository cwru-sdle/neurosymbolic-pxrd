"""
phase_fraction_conversion.py

The bridge between GSAS-II phase SCALE and reported WEIGHT fraction.

    W_i = S_i * M_i / sum_j (S_j * M_j)

S = per-phase Scale (what GetIntensityCorr multiplies, what a forward
model consumes).  M = unit cell mass, g/mol, fixed by composition.

NO unit-cell volume term. GSAS-II already applies Vst = 1/V inside the
intensity correction, so volume is absorbed. Verified against 473 rows of
refined Ti-6Al-4V labels: the S*M form reproduces the reported WgtFrac to
max error 1.3e-4; the S*M*V form is wrong by 8.2e-2.

Conflating the two is a silent unit error: for Ti64 in a steel container
the steel:alpha ratio is 0.145 by Scale but 0.347 by WgtFrac.
"""

ATOMIC_MASS = {"Ti": 47.867, "V": 50.9415, "Al": 26.9815, "Fe": 55.845,
               "Nb": 92.906, "Cr": 51.996, "Ni": 58.693, "O": 15.999}

# Cell masses for the Whitney et al. (2025) three-phase system, from the CIF
# compositions x the number of atoms per cell.
CELL_MASS = {
    "steel": 4 * ATOMIC_MASS["Fe"],                                        # FCC, 4 Fe
    "alpha": 2 * (0.90*ATOMIC_MASS["Ti"] + 0.04*ATOMIC_MASS["V"]
                  + 0.06*ATOMIC_MASS["Al"]),                               # HCP, 2 sites
    "beta":  2 * (0.25*ATOMIC_MASS["Al"] + 0.25*ATOMIC_MASS["Ti"]
                  + 0.50*ATOMIC_MASS["V"]),                                # BCC, 2 sites
}   # -> steel 223.380, alpha 93.474, beta 88.366


def cell_mass_from_sites(sites):
    """Cell mass from a list of (species, occupancy) pairs."""
    return sum(ATOMIC_MASS[sp] * occ for sp, occ in sites)


def scale_to_weight(scales, phases=("steel", "alpha", "beta"), cell_mass=None):
    """Scale fractions -> weight fractions. Both normalised to sum 1."""
    M = cell_mass or CELL_MASS
    num = [s * M[p] for s, p in zip(scales, phases)]
    tot = sum(num)
    return [n / tot for n in num] if tot > 0 else [0.0] * len(scales)


def weight_to_scale(weights, phases=("steel", "alpha", "beta"), cell_mass=None):
    """Weight fractions -> scale fractions (inverse of the above)."""
    M = cell_mass or CELL_MASS
    num = [w / M[p] for w, p in zip(weights, phases)]
    tot = sum(num)
    return [n / tot for n in num] if tot > 0 else [0.0] * len(weights)