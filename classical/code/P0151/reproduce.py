"""Sykes, Gaunt, Roberts and Wyles, J. Phys. A 5, 624 (1972), Eqs. (2.1), (3.1), (4.3) and (5.1).

Ising model on the triangular, square and honeycomb lattices, with energy -J
for a parallel pair of neighbours,
    H = -J Σ_<ij> σ_i σ_j,  σ = ±1.
High-temperature series in K = J/kT for the susceptibility.
"""
import json
from math import sqrt
import glc
import glc.experimental as ex

# The order counts two powers of K that belong to the field, so the susceptibility goes to
# K^16 on the triangular, K^21 on the square and K^16 on the honeycomb lattice.
# The paper goes to orders 16, 21 and 32.
lattices = {  # Order, lattice vectors and sites. Neighbours are at distance one.
    "tri_ising": (18, [[1, 0], [1/2, sqrt(3)/2]], [[0, 0]]),
    "sq_ising": (23, [[1, 0], [0, 1]], [[0, 0]]),
    "hon_ising": (18, [[3/2, sqrt(3)/2], [3/2, -sqrt(3)/2]], [[0, 0], [1, 0]]),
}
data = {}
for name, (order, vectors, sites) in lattices.items():
    cell = glc.unit_cell(*vectors)
    for position in sites:
        cell.add_site(position)
    model = glc.model(cell, spin=glc.classical_ising())
    model.add_exchange(glc.neighbours(cell), -1)

    # The first two lattices have more than the default limit of 100,000 graphs.
    calc = ex.renormalized_high_temperature(model, order=order, arithmetic="rational",
                                            limits={"max_clusters": 2_000_000})
    calc.add_observable("spin", glc.spin("z"))
    chi = calc.run(threads=8).susceptibility("spin").coefficients
    data[name] = [str(c) for c in chi[1:]]  # T χ

with open("result.json", "w") as f:
    json.dump(data, f)
