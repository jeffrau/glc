"""Betts and Lee, Phys. Rev. Lett. 20, 1507 (1968). Spin-1/2 XY ferromagnet on the fcc lattice.

    H = -J Σ_<ij> (a†_i a_j + a_i a†_j) = -2J Σ_<ij> (Sˣ_i Sˣ_j + Sʸ_i Sʸ_j),  Eq. (1).
High-temperature series per site in K = J/kT: the specific heat C/k through K⁹, and the
fluctuation of the order parameter through K⁷, Eq. (5),
    Y = Σ_j <a†_i a_j + a†_j a_i> = <(Σ_i 2Sˣ_i)²>/N.
Eq. (1) also writes the exchange as σˣ_i σˣ_j + σʸ_i σʸ_j. With Pauli matrices that is twice as
large. The printed C/k = 3K² + ... holds for the first form.
"""
import json
import glc

cell = glc.unit_cell([0, 1, 1], [1, 0, 1], [1, 1, 0])
cell.add_site([0, 0, 0])
model = glc.model(cell, spin=0.5)
model.add_exchange(glc.neighbours(cell), [[-2, 0, 0], [0, -2, 0], [0, 0, 0]])

heat = glc.high_temperature(model, order=9, algorithm="abstract_graphs").run(threads=8)

calc = glc.high_temperature(model, order=7, algorithm="abstract_graphs")
calc.add_static_structure_factor({"2Sx": glc.spin([2, 0, 0])})
fluctuation = calc.run(threads=8)

with open("result.json", "w") as f:
    json.dump({"C": heat.heat_capacity().coefficients,
               "Y": fluctuation.variance("2Sx").coefficients}, f)
