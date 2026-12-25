"""Butera and Pernici, Physica A 507, 22 (2018). Blume-Capel model with spin S = 1 and 3/2.

    H/k_BT = -(K/S²) Σ_<ij> s_i s_j + (D/S²) Σ_i s_i² - (h/S) Σ_i s_i,  Eq. (1),
where s = -S, ..., S, K = J/k_BT, and D = KΔ/J and h = KH/J are the crystal and magnetic fields,
as in the caption of Table 8. The text below Eq. (1) has h = -KH/J.
Two expansions of log Z per site are calculated.

High temperature, Eq. (3) and Table 8, for S = 1 on the simple cubic lattice:
    log Z = g_0(D, h) + Σ_n g_n(D, h) Kⁿ.
Low temperature, Eqs. (6), (13) and (14) and Table 7, about the state with every s = S:
    log Z = qK/2 + h - D + Σ_n L_n(u, x) μⁿ,
with μ = exp(-h/S), u = exp(-K/S²), x = exp(D/S²) and q neighbours.
"""
import json
import numpy as np
from numpy.polynomial.chebyshev import chebpts1
import glc

sz = glc.spin_components()[2]
sz_sz = np.diag([0, 0, 1])
square = [[1, 0], [0, 1]]
sc = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
bcc = [[-1/2, 1/2, 1/2], [1/2, -1/2, 1/2], [1/2, 1/2, -1/2]]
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

# 4. Low temperature. Count s from the state s = S with d = S - s. Then
#     Z ∝ Σ Π_i μ^d_i u^(qS d_i) x^(d_i (2S - d_i)) Π_<ij> u^(-d_i d_j).
# The factor u^(qS d_i) has all q neighbours in the state s = S, also on a finite cluster.
# The variance of d is (μ∂/∂μ)² log Z = Σ_n n² L_n μⁿ, calculated on a grid of μ from 0 to 1/2.
# Every site of a cluster must have d > 0, so clusters of n sites are enough for L_n.
for q, vectors in [(4, square), (6, sc), (8, bcc)]:
    for S in [1, 1.5]:
        order = 7 if (q, S) == (6, 1) else 2  # Table 7 is for S = 1 on the simple cubic lattice.
        d = np.arange(2*S + 1)
        for u, x in [(0.875, 1.5), (0.75, 2.0), (0.8, 0.8)]:
            mu_grid = (1 + chebpts1(18))/4
            variance = []
            for mu in mu_grid:
                energy = -d*np.log(mu*u**(q*S)) - d*(2*S - d)*np.log(x)
                model = glc.model(glc.unit_cell(*vectors))
                model.add_local(np.diag(energy).tolist(), {"d": np.diag(d).tolist()},
                                position=[0]*len(vectors), physical_spins=1)
                model.add_product(glc.neighbours(model.cell), "d", "d", float(np.log(u)))
                calc = glc.nlce(model, order=order, betas=1, symmetry=True)
                calc.add_observable("d", glc.onsite([np.diag(d).tolist()]))
                sums = calc.run(threads=8).susceptibility("d").values  # through 1, 2, ... sites
                variance.append([row[0] for row in sums])
            data[f"low {q} {S} {u} {x}"] = {"mu": mu_grid.tolist(), "variance": variance}

with open("result.json", "w") as f:
    json.dump(data, f)
