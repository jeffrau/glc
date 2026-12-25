"""Sykes, J. Math. Phys. 2, 52 (1961), Eqs. (29)-(31), (34) and (36).

Ising model on the honeycomb, triangular and square lattices,
    H = -J Σ_<ij> σ_i σ_j,  σ = ±1.
High-temperature series in K = J/kT for ln Z per site and the susceptibility.
"""
import json
from math import sqrt
import glc
import glc.experimental as ex

# The order counts two powers of K that belong to the field, so the susceptibility goes to
# K^16 on the honeycomb, K^13 on the triangular and K^17 on the square lattice.
# The paper goes to orders 24, 12 and 15.
lattices = {  # Order, lattice vectors and sites. Neighbours are at distance one.
    "hon_ising": (18, [[3/2, sqrt(3)/2], [3/2, -sqrt(3)/2]], [[0, 0], [1, 0]]),
    "tri_ising": (15, [[1, 0], [1/2, sqrt(3)/2]], [[0, 0]]),
    "sq_ising": (19, [[1, 0], [0, 1]], [[0, 0]]),
}
data = {}
for name, (order, vectors, sites) in lattices.items():
    cell = glc.unit_cell(*vectors)
    for position in sites:
        cell.add_site(position)
    model = glc.model(cell, spin=glc.classical_ising())
    model.add_exchange(glc.neighbours(cell), -1)

    calc = ex.renormalized_high_temperature(model, order=order, arithmetic="rational")
    calc.add_observable("spin", glc.spin("z"))
    thermal = calc.run(threads=8)
    data[name] = {"log Z": [str(c) for c in thermal.log_partition().coefficients],
                  "T chi": [str(c) for c in thermal.susceptibility("spin").coefficients[1:]]}

with open("result.json", "w") as f:
    json.dump(data, f)
