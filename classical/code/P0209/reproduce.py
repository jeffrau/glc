"""Oitmaa, J. Phys. A 15, 573 (1982), Table 1. Triangular-lattice Ising model.

First neighbours (sum over <ij>) and second neighbours (sum over [ij]), Eq. (1) without the field,
    H = -J1 Σ_<ij> σ_i σ_j - J2 Σ_[ij] σ_i σ_j,  σ = ±1.
High-temperature series in K1 = J1/kT and K2 = J2/kT for ln Z, for the susceptibility χ_F to a
uniform field, and for the response χ_P to a field that differs between three sublattices.
"""
import json
from math import sqrt
import glc
import glc.experimental as ex

data = {"ln Z": [], "T chi_F": [], "T chi_three": []}

# With J1 = 1 and J2 = r, the coefficient of (1/T)^n is a polynomial in r of degree n.
# Its values at r = 0, 1, ..., n fix every term K1^(n-j) K2^j.
# The order counts two powers of 1/T that belong to the field, so 9 gives ln Z through total
# degree 9 and T χ_F through 7. The paper goes to 11 and 10.
cell = glc.unit_cell([1, 0], [1/2, sqrt(3)/2])
cell.add_site([0, 0])
for r in range(10):
    model = glc.model(cell, spin=glc.classical_ising())
    model.add_exchange(glc.neighbours(cell), -1)
    if r:
        model.add_exchange(glc.neighbours(cell, shell=2), -r)
    calc = ex.renormalized_high_temperature(model, order=9, arithmetic="rational")
    calc.add_observable("spin", glc.spin("z"))
    result = calc.run(threads=8)
    data["ln Z"].append([str(c) for c in result.log_partition().coefficients])
    data["T chi_F"].append([str(c) for c in result.susceptibility("spin").coefficients[1:]])

# The same with a cell of three sites, one on each sublattice, and the fields 1, -1 and 0 on them.
# Through degree 6. The paper goes to 10.
three = glc.unit_cell([3/2, sqrt(3)/2], [0, sqrt(3)])
for position in ([0, 0], [1, 0], [1/2, sqrt(3)/2]):
    three.add_site(position)
for r in range(7):
    model = glc.model(three, spin=glc.classical_ising())
    model.add_exchange(glc.neighbours(three), -1)
    if r:
        model.add_exchange(glc.neighbours(three, shell=2), -r)
    calc = ex.renormalized_high_temperature(model, order=8, arithmetic="rational")
    calc.add_observable("spin", glc.spin("z", weights=[1, -1, 0]))
    chi = calc.run(threads=8).susceptibility("spin").coefficients
    data["T chi_three"].append([str(c) for c in chi[1:]])

# Correlations <σ_0 σ_r> for every r, through K^10, with first neighbours only.
# They give some of the higher terms. Here σ = 2Sᶻ for a spin 1/2.
model = glc.model(cell, spin=0.5)
model.add_exchange(glc.neighbours(cell), [[0, 0, 0], [0, 0, 0], [0, 0, -4]])
calc = glc.high_temperature(model, order=10, algorithm="abstract_graphs", arithmetic="rational")
calc.add_static_structure_factor({"spin": glc.spin([0, 0, 2])})
pairs = calc.run().connected_correlations("spin", "spin")
data["correlations"] = [[r, [str(c) for c in g]] for r, g in pairs.items()]

with open("result.json", "w") as f:
    json.dump(data, f)
