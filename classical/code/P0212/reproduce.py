"""Oitmaa and Velgakis, J. Phys. A 19, L553 (1986), Eq. (2) and Table 2.

Ising model on the square lattice with a nearest-neighbour coupling J1 and a diagonal coupling J2,
    H = -J1 Σ_<ij> σ_i σ_j - J2 Σ_<<ij>> σ_i σ_j,  σ = ±1.
High-temperature series for ln Z per site in K1 = J1/kT and K2 = J2/kT.
"""
import json
import glc
import glc.experimental as ex

cell = glc.unit_cell([1, 0], [0, 1])
cell.add_site([0, 0])
data = {"ln Z": []}

# All terms through total order 11. At fixed r = J2/J1 this is a series in K1, whose coefficient
# of K1ⁿ is a polynomial of degree n in r. The 12 values of r separate the powers of K1 and K2.
for r in range(12):
    model = glc.model(cell, spin=glc.classical_ising())
    model.add_exchange(glc.neighbours(cell), -1)
    if r > 0:
        model.add_exchange(glc.neighbours(cell, shell=2), -r)
    calc = ex.renormalized_high_temperature(model, order=11, arithmetic="rational")
    data["ln Z"].append([str(c) for c in calc.run(threads=8).log_partition().coefficients])

# The table goes to total order 14. Some of its terms follow from the correlations <Sᶻ_0 Sᶻ_r>
# of the square lattice with nearest neighbours only (see compare.py).
# Here σ = 2Sᶻ and H = -Σ_<ij> Sᶻ_i Sᶻ_j, so that K1 = 1/4kT. The series are in 1/kT.
model = glc.model(cell, spin=1/2)
model.add_exchange(glc.neighbours(cell), [[0, 0, 0], [0, 0, 0], [0, 0, -1]])
calc = glc.high_temperature(model, order=14, algorithm="abstract_graphs", arithmetic="rational")
calc.add_static_structure_factor({"Sz": glc.spin("z")})
pairs = calc.run(threads=8).connected_correlations("Sz", "Sz")
data["correlations"] = [[r, [str(c) for c in series]] for r, series in pairs.items()]

with open("result.json", "w") as f:
    json.dump(data, f)
