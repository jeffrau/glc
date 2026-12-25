"""Oitmaa and Velgakis, J. Phys. A 20, 1495 (1987), Tables 1, 2(a), 3(a) and 4.

Biaxial next-nearest-neighbour Ising (BNNNI) model on the square lattice,
    H = -J Σ_<ij> σ_i σ_j - J' Σ_[ij] σ_i σ_j,  σ = ±1 (s in the paper),
where [ij] are pairs two lattice spacings apart along x or y.
High-temperature series in K = J/kT and K' = J'/kT for ln Z per site and
    χ(q) = Σ_r <σ_0 σ_r> exp(2πi q·r).
"""
import json
import glc
import glc.experimental as ex

cell = glc.unit_cell([1, 0], [0, 1])
site = cell.add_site([0, 0])
data = {"ln Z": [], "chi": []}

# ln Z through total order 11 and χ(0) through order 9, since the order counts two powers of 1/T
# that belong to the field. At fixed r = J'/J these are series in K, whose coefficient of Kⁿ is
# a polynomial of degree n in r. The 12 values of r separate the powers of K and K'.
for r in range(12):
    model = glc.model(cell, spin=glc.classical_ising())
    model.add_exchange(glc.neighbours(cell), -1)
    if r > 0:
        model.add_exchange(site, site, [2, 0], -r)
        model.add_exchange(site, site, [0, 2], -r)
    calc = ex.renormalized_high_temperature(model, order=11, arithmetic="rational")
    calc.add_observable("σ", glc.spin("z"))
    result = calc.run(threads=8)
    data["ln Z"].append([str(c) for c in result.log_partition().coefficients])
    data["chi"].append([str(c) for c in result.susceptibility("σ").coefficients[1:]])

def ising(J):
    return [[0, 0, 0], [0, 0, 0], [0, 0, -4*J]]  # σ_i σ_j = 4 Sᶻ_i Sᶻ_j

# χ(q) for J = -J' and q = (0.22, 0.22), in powers of K' through 8. The paper goes to 11.
model = glc.model(cell, spin=1/2)
model.add_exchange(glc.neighbours(cell), ising(-1))
model.add_exchange(site, site, [2, 0], ising(1))
model.add_exchange(site, site, [0, 2], ising(1))
calc = glc.high_temperature(model, order=8, algorithm="abstract_graphs", arithmetic="rational")
calc.add_static_structure_factor({"σ": glc.spin([0, 0, 2])})
chi = calc.run(threads=8).variance("σ", momentum=[0.22, 0.22])
data["chi_q"] = list(chi.coefficients)

# Tables 1 and 4 go to total orders 11 and 12. Some of the terms beyond those above follow from
# the correlations <σ_0 σ_r> with nearest neighbours only, in powers of K (see compare.py).
model = glc.model(cell, spin=1/2)
model.add_exchange(glc.neighbours(cell), ising(1))
calc = glc.high_temperature(model, order=11, algorithm="abstract_graphs", arithmetic="rational")
calc.add_static_structure_factor({"σ": glc.spin([0, 0, 2])})
pairs = calc.run(threads=8).connected_correlations("σ", "σ")
data["correlations"] = [[r, [str(c) for c in series]] for r, series in pairs.items()]

with open("result.json", "w") as f:
    json.dump(data, f)
