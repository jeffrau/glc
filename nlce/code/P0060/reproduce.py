"""Romen and Läuchli, Phys. Rev. Research 2, 043009 (2020), Fig. 6, curve for N = 2.

SU(N) Heisenberg antiferromagnet on the square lattice, Eq. (3),
    H = J Σ_<ij> (P_ij - 1/N)/2,
where P_ij exchanges the states of two sites. For N = 2 this is J Σ_<ij> S_i·S_j with S = 1/2.
Numerical linked cluster expansion in squares for the energy and entropy per site, summed
through five squares, with J = 1.
"""
import json
import glc

# Every second square of the lattice is a unit, so that each bond belongs to one unit.
cell = glc.unit_cell([1, 1], [1, -1])
a, b = cell.add_site([0, 0]), cell.add_site([1, 0])
model = glc.model(cell, spin=0.5)
model.add_exchange(glc.neighbours(cell), 1)
squares = glc.units([[a, b, a.at([1, 0]), b.at([0, -1])]])

# The figure shows entropy against energy, so the temperatures only trace out the curve. These
# are equally spaced in 1/T, down to T = 0.5 at the end of the paper's curve.
T = [500/i for i in range(1, 1001)]
# Double precision is enough for this figure, and faster for clusters of 16 spins.
calc = glc.nlce(model, expansion=squares, order=5, temperatures=T, arithmetic="double")
result = calc.run(threads=8)

data = {"T": T, "energy": result.energy.at_order(5), "entropy": result.entropy().at_order(5)}
with open("result.json", "w") as f:
    json.dump(data, f)
