"""Betts and Ditzian, Can. J. Phys. 46, 971 (1968), Eqs. [3], [4], [6], [7] and [10].

Ising model on the cristobalite lattice of corner-sharing tetrahedra (six neighbours),
also known as the pyrochlore lattice,
    H = -J Σ_<ij> σ_i σ_j - mH Σ_i σ_i,  σ = ±1.
High-temperature series in K = J/kT for ln Z per site and the zero-field susceptibility.
"""
import json
import glc
import glc.experimental as ex

cell = glc.unit_cell([0, 2, 2], [2, 0, 2], [2, 2, 0])
for position in ([0, 0, 0], [0, 1, 1], [1, 0, 1], [1, 1, 0]):
    cell.add_site(position)
model = glc.model(cell, spin=glc.classical_ising())
model.add_exchange(glc.neighbours(cell), -1)

# The order counts two powers of 1/T that belong to the field, so 12 gives the
# susceptibility through K^10, the last term in the paper. ln Z goes to v^11 there.
calc = ex.renormalized_high_temperature(model, order=12, arithmetic="rational")
calc.add_observable("spin", glc.spin("z"))
result = calc.run(threads=8)

data = {"ln Z": [str(c) for c in result.log_partition().coefficients],
        "T chi": [str(c) for c in result.susceptibility("spin").coefficients[1:]]}
with open("result.json", "w") as f:
    json.dump(data, f)
