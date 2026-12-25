"""Abe, Dotera and Ogawa, Prog. Theor. Phys. 85, 509 (1991), Tables II and III.

Ising model on the honeycomb and kagome lattices,
    H = -J Σ_<ij> s_i s_j,  s = ±1.
High-temperature series in K = J/kT for ln Z per spin. The triangular lattice is
included because it determines both series to higher order (see compare.py).
"""
import json
from math import sqrt
import glc
import glc.experimental as ex

# Highest order, lattice vectors and sites.
lattices = {
    "hon_ising": (18, [[3/2, sqrt(3)/2], [3/2, -sqrt(3)/2]], [[0, 0], [1, 0]]),
    "kag_ising": (15, [[2, 0], [1, sqrt(3)]], [[0, 0], [1, 0], [1/2, sqrt(3)/2]]),
    "tri_ising": (19, [[1, 0], [1/2, sqrt(3)/2]], [[0, 0]]),
}
data = {}
for name, (order, vectors, sites) in lattices.items():
    cell = glc.unit_cell(*vectors)
    for position in sites:
        cell.add_site(position)
    model = glc.model(cell, spin=glc.classical_ising())
    model.add_exchange(glc.neighbours(cell), -1)

    # The triangular lattice needs more graphs than the default limit of 100,000.
    calc = ex.renormalized_high_temperature(model, order=order, arithmetic="rational",
                                            limits={"max_clusters": 2_000_000})
    ln_Z = calc.run(threads=8).log_partition().coefficients
    data[name] = [str(c) for c in ln_Z]

with open("result.json", "w") as f:
    json.dump(data, f)
