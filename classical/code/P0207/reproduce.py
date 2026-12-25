"""Oitmaa, J. Phys. A 14, 1159 (1981), Table 1. Square-lattice Ising model.

First neighbours (sum over <ij>) and second neighbours along the diagonals (sum over [ij]),
    H = -J1 Σ_<ij> σ_i σ_j - J2 Σ_[ij] σ_i σ_j,  σ = ±1.
High-temperature series in K1 = J1/kT and K2 = J2/kT for ln Z and for the susceptibilities to a
uniform field (χ_F) and to a field (-1)^x that alternates between columns (χ_SAF).
"""
import json
import glc
import glc.experimental as ex

cell = glc.unit_cell([1, 0], [0, 1])
site = cell.add_site([0, 0])

data = {"ln Z": [], "T chi_F": [], "T chi_SAF": []}

# With J1 = 1 and J2 = r, the coefficient of (1/T)^n is a polynomial in r of degree n.
# Its values at r = 0, 1, ..., n fix every term K1^(n-j) K2^j.
# The order counts two powers of 1/T that belong to the field, so 11 gives ln Z through total
# degree 11 and T χ_F through 9. The paper goes to 12 and 11.
for r in range(12):
    model = glc.model(cell, spin=glc.classical_ising())
    model.add_exchange(glc.neighbours(cell), -1)
    if r:
        model.add_exchange(glc.neighbours(cell, shell=2), -r)
    calc = ex.renormalized_high_temperature(model, order=11, arithmetic="rational")
    calc.add_observable("spin", glc.spin("z"))
    result = calc.run(threads=8)
    data["ln Z"].append([str(c) for c in result.log_partition().coefficients])
    data["T chi_F"].append([str(c) for c in result.susceptibility("spin").coefficients[1:]])

# Flipping the spins in every other column turns the field (-1)^x into a uniform one and changes
# the sign of the horizontal and diagonal bonds. T χ_SAF through degree 8. The paper goes to 11.
for r in range(9):
    model = glc.model(cell, spin=glc.classical_ising())
    model.add_exchange(site, site, [1, 0], 1)
    model.add_exchange(site, site, [0, 1], -1)
    if r:
        model.add_exchange(glc.neighbours(cell, shell=2), r)
    calc = ex.renormalized_high_temperature(model, order=10, arithmetic="rational")
    calc.add_observable("spin", glc.spin("z"))
    chi = calc.run(threads=8).susceptibility("spin").coefficients
    data["T chi_SAF"].append([str(c) for c in chi[1:]])

# Correlations <σ_0 σ_r> for every r, through K^11, on the square lattice with first neighbours
# only. They give some of the higher terms. Here σ = 2Sᶻ for a spin 1/2.
model = glc.model(cell, spin=0.5)
model.add_exchange(glc.neighbours(cell), [[0, 0, 0], [0, 0, 0], [0, 0, -4]])
calc = glc.high_temperature(model, order=11, algorithm="abstract_graphs", arithmetic="rational")
calc.add_static_structure_factor({"spin": glc.spin([0, 0, 2])})
pairs = calc.run().connected_correlations("spin", "spin")
data["correlations"] = [[r, [str(c) for c in g]] for r, g in pairs.items()]

with open("result.json", "w") as f:
    json.dump(data, f)
