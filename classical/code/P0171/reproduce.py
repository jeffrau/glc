"""Oitmaa and Elliott, Can. J. Phys. 48, 2383 (1970), Eqs. [2.7], [3.10], [3.11] and Table IV.

Ising model on the octahedral lattice of corner-sharing octahedra (eight neighbours),
    H = -J Σ_<ij> σ_i σ_j,  σ = ±1.
High-temperature series in K = J/kT for ln Z per site and the susceptibility.
"""
import json
import glc
import glc.experimental as ex

# The spins sit at the edge centres of a simple cubic lattice with spacing two.
cell = glc.unit_cell([2, 0, 0], [0, 2, 0], [0, 0, 2])
for position in ([1, 0, 0], [0, 1, 0], [0, 0, 1]):
    cell.add_site(position)
model = glc.model(cell, spin=glc.classical_ising())
model.add_exchange(glc.neighbours(cell), -1)

# The order counts two powers of 1/T that belong to the field, so 11 gives the
# susceptibility through K^9, the last term in the paper. ln Z goes to v^15 there.
calc = ex.renormalized_high_temperature(model, order=11, arithmetic="rational")
calc.add_observable("spin", glc.spin("z"))
result = calc.run(threads=8)

data = {"ln Z": [str(c) for c in result.log_partition().coefficients],
        "T chi": [str(c) for c in result.susceptibility("spin").coefficients[1:]]}
with open("result.json", "w") as f:
    json.dump(data, f)
