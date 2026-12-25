"""Domb, J. Phys. C 4, L325 (1971). Dilute Ising ferromagnet, Eqs. (1)-(10).

Each site is magnetic with probability p1 and then carries σ = ±1. The magnetic sites have
    ℋ = -J Σ_<ij> σ_i σ_j - mH Σ_i σ_i.
The paper expands the averaged ln Z in f = exp(4βJ) - 1 at fixed μ = exp(-2βmH).

Here every site is magnetic, and ln Z per site is expanded in K = βJ through K² at fixed μ.
compare.py adds the dilution.
"""
import json
from math import sqrt
import glc

lattices = {
    "square": [[1, 0], [0, 1]],
    "triangular": [[1, 0], [1/2, sqrt(3)/2]],
    "cubic": [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
}
data = {}
for lattice, vectors in lattices.items():
    cell = glc.unit_cell(*vectors)
    site = cell.add_site([0]*len(vectors))
    data[lattice] = {}
    for r in (1, 2, 3):
        # One state with σ = -1 and r states with σ = +1. This is the field μ = 1/r at every temperature.
        sigma = [-1] + [1]*r
        states = range(r + 1)
        space = glc.local_space([[0]*(r + 1) for _ in states],
                                {"s": [[sigma[i]*(i == j) for j in states] for i in states]}, physical_spins=1)
        model = glc.model(cell, sites={site: space})
        model.add_product(glc.neighbours(cell), "s", "s", -1)
        calc = glc.high_temperature(model, order=2)
        data[lattice][r] = calc.run().log_partition().coefficients

with open("result.json", "w") as f:
    json.dump(data, f)
