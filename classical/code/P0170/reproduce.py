"""Leu, Betts and Elliott, Can. J. Phys. 47, 1671 (1969), Eqs. [4.2]-[4.5], [4.7] and [4.8].

Ising model on the hydrogen peroxide lattice (three neighbours) and on the hypertriangular
lattice (six neighbours), which is one of its two sublattices,
    H = -J Σ_<ij> σ_i σ_j,  σ = ±1.
High-temperature series in K = J/kT for ln Z per site and the susceptibility.
"""
import json
import glc
import glc.experimental as ex

# Highest order, lattice vectors and sites. The order counts two powers of 1/T that belong
# to the field, so 12 and 16 give the susceptibility through K^10 and K^14.
lattices = {
    "hypertri": (12, [[4, 0, 0], [0, 4, 0], [0, 0, 4]],
                 [[0, 0, 0], [3, 3, 2], [1, 2, 3], [2, 1, 1]]),
    "peroxide": (16, [[-2, 2, 2], [2, -2, 2], [2, 2, -2]],
                 [[0, 0, 0], [1, 1, 0], [-1, 0, 1], [0, -1, -1]]),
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
    result = calc.run(threads=8)
    data[name] = {"ln Z": [str(c) for c in result.log_partition().coefficients],
                  "T chi": [str(c) for c in result.susceptibility("spin").coefficients[1:]]}

with open("result.json", "w") as f:
    json.dump(data, f)
