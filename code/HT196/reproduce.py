"""Butera and Pernici, Physica A 507, 22 (2018). Blume-Capel model with spin S = 1.

    H/k_BT = -(K/S²) Σ_<ij> s_i s_j + (D/S²) Σ_i s_i² - (h/S) Σ_i s_i,  Eq. (1),
where s = -S, ..., S, K = J/k_BT, and D = KΔ/J and h = KH/J are the crystal and magnetic fields,
as in the caption of Table 8. The text below Eq. (1) has h = -KH/J.
The high-temperature expansion of log Z per site is calculated, Eq. (3) and Table 8, on the
simple cubic lattice:
    log Z = g_0(D, h) + Σ_n g_n(D, h) Kⁿ.
"""
import json
import numpy as np
from numpy.polynomial.chebyshev import chebpts1
import glc

sz = glc.spin_components()[2]
sz_sz = np.diag([0, 0, 1])
sc = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
data = {}

# 1. Table 8 at D = h = 0, with derivatives with respect to h. The jth derivative of log Z has
# j powers of β that belong to the field H, so order 11 gives it through K^(11-j).
model = glc.model(glc.unit_cell(*sc))
site = model.add_spin(1, [0, 0, 0])
model.add_exchange(glc.neighbours(model.cell), (-sz_sz).tolist())
calc = glc.high_temperature(model, order=11, field_order=6, algorithm="abstract_graphs",
                            arithmetic="rational")
calc.add_observable("s", glc.spin("z"))
result = calc.run(threads=8)
data["zero"] = result.log_partition().coefficients_text
for j in [2, 4, 6]:
    data[f"field {j}"] = result.field_derivative("s", j).coefficients_text[j:]

# 2. Table 8 at fixed Δ and H, in units of J. Then D and h are proportional to K, and the powers
# of K mix the coefficients g_n.
for Delta, H in [(0.5, 0.25), (-0.5, 0.5)]:
    model = glc.model(glc.unit_cell(*sc))
    site = model.add_spin(1, [0, 0, 0])
    model.set_onsite(site, Delta*sz**2 - H*sz)
    model.add_exchange(glc.neighbours(model.cell), (-sz_sz).tolist())
    result = glc.high_temperature(model, order=9, symmetry=True).run(threads=8)
    data[f"physical {Delta} {H}"] = result.log_partition().coefficients

# 3. Table 8 at fixed D and h, given by A = <s> and B = <s²> of a free spin, Eq. (15).
# The variance of the bond term is ∂²(log Z)/∂K² = Σ_n n(n-1) g_n Kⁿ⁻². It is calculated on a
# grid of K, and compare.py fits a polynomial. Clusters of 8 sites are exact for n up to 7.
for A, B in [(0.25, 0.75), (0.375, 0.625)]:
    h = np.arctanh(A/B)
    D = np.log(2*(1 - B)/np.sqrt(B**2 - A**2))
    K_grid = 0.2*chebpts1(22)
    variance = []
    for K in K_grid:
        model = glc.model(glc.unit_cell(*sc))
        site = model.add_spin(1, [0, 0, 0])
        model.set_onsite(site, float(D)*sz**2 - float(h)*sz)
        bonds = glc.neighbours(model.cell)
        model.add_exchange(bonds, (-K*sz_sz).tolist())
        calc = glc.nlce(model, order=8, betas=1, symmetry=True)
        calc.add_observable("bond", glc.bond_operator(bonds, sz_sz.tolist()))
        variance.append(calc.run(threads=8).susceptibility("bond").at_order(8)[0])
    data[f"fixed {A} {B}"] = {"K": K_grid.tolist(), "variance": variance}

with open("result.json", "w") as f:
    json.dump(data, f)
