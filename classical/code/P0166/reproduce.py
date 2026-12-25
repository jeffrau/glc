"""Domb and Sykes, Proc. R. Soc. A 240, 214 (1957), Eqs. (3) and (14), Tables 1 and 4.

Ising model with spin s on five lattices,
    H = -(J/2s²) Σ_<ij> Sᶻ_i Sᶻ_j.
J is the energy gained when two neighbours with |Sᶻ| = s turn from antiparallel to parallel.
High-temperature series for Σ_r <Sᶻ_0 Sᶻ_r>, which is proportional to kT times the susceptibility.
"""
import json
from math import sqrt
import glc

lattices = {
    "sq":  [[1, 0], [0, 1]],
    "sc":  [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
    "bcc": [[-1, 1, 1], [1, -1, 1], [1, 1, -1]],
    "tri": [[1, 0], [1/2, sqrt(3)/2]],
    "fcc": [[0, 1, 1], [1, 0, 1], [1, 1, 0]],
}
# Lattice, 2s and the highest power of 1/T that the paper gives.
cases = [("sq", 1, 9), ("sc", 1, 9), ("bcc", 1, 9), ("tri", 1, 8), ("fcc", 1, 8),
         ("fcc", 2, 6), ("fcc", 3, 4), ("fcc", 4, 4), ("fcc", 5, 4)]

data = {}
for lattice, twice_s, order in cases:
    cell = glc.unit_cell(*lattices[lattice])
    cell.add_site([0]*len(lattices[lattice]))
    model = glc.model(cell, spin=twice_s/2)
    # Energies in units of J/2s².
    model.add_exchange(glc.neighbours(cell), [[0, 0, 0], [0, 0, 0], [0, 0, -1]])
    calc = glc.high_temperature(model, order=order, algorithm="abstract_graphs",
                                arithmetic="rational")
    calc.add_static_structure_factor({"Sz": glc.spin("z")})
    total = calc.run(threads=8).variance("Sz")  # the sum over all r
    data[f"{lattice}{twice_s}"] = [str(c) for c in total.coefficients]

with open("result.json", "w") as f:
    json.dump(data, f)
