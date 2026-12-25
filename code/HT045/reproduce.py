"""Rogiers, Grundke and Betts, Can. J. Phys. 57, 1719 (1979). Spin-1/2 XY model in two dimensions.

Eq. [1.1] in zero field, in terms of spins, is
    H = -2J Σ_<rr'> (Sˣ_r Sˣ_r' + Sʸ_r Sʸ_r').
Correlations <σˣ_0 σˣ_r> of Pauli matrices for every r on the square and triangular lattices,
in powers of K = J/k_BT through K⁸. The paper goes to K⁹.
"""
import json
from math import sqrt
import glc

lattices = {
    "square": [[1, 0], [0, 1]],
    "triangle": [[1, 0], [1/2, sqrt(3)/2]],
}

data = {}
for name, vectors in lattices.items():
    cell = glc.unit_cell(*vectors)
    cell.add_site([0, 0])
    model = glc.model(cell, spin=0.5)
    model.add_exchange(glc.neighbours(cell), [[-2, 0, 0], [0, -2, 0], [0, 0, 0]])

    # The triangular lattice has more than the default limit of 100,000 clusters.
    calc = glc.high_temperature(model, order=8, limits={"max_clusters": 8_000_000})
    calc.add_static_structure_factor({"σx": glc.spin([2, 0, 0])})
    pairs = calc.run(threads=8).connected_correlations("σx", "σx")
    # The mean of σˣ is zero, so these are the full correlations. r is (a, b, 0) in units of the
    # two lattice vectors.
    data[name] = [[r, [c.real for c in series]] for r, series in pairs.items()]

with open("result.json", "w") as f:
    json.dump(data, f)
