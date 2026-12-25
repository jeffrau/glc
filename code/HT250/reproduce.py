"""Roder, Adler and Janke, Physica A 265, 28 (1999). Random-bond Ising model on the square lattice,

    H = -Σ_<ij> J_ij σ_i σ_j,  σ = ±1,  J_ij = J1 or J2 with probability 1/2 each.
This script calculates the pure lattice, J_ij = J1, in powers of k = 2βJ1: ln Z and the
susceptibility Σ_j <σ_0 σ_j> per site through k¹¹. compare.py averages over the bonds.
"""
import json
import glc

cell = glc.unit_cell([1, 0], [0, 1])
cell.add_site([0, 0])
model = glc.model(cell, spin=0.5)
# With σ = 2Sᶻ, βJ1 σσ = 2k SᶻSᶻ, so β in GLC is k.
model.add_exchange(glc.neighbours(cell), [[0, 0, 0], [0, 0, 0], [0, 0, -2]])

# The order counts two powers of β that belong to the field, so 13 gives k¹¹.
calc = glc.high_temperature(model, order=13, algorithm="abstract_graphs", arithmetic="rational")
calc.add_observable("sigma", glc.spin([0, 0, 2]))
result = calc.run(threads=8)

data = {"log Z": result.log_partition().coefficients_text[:12],
        "chi": result.susceptibility("sigma").coefficients_text[1:]}  # without its factor β

with open("result.json", "w") as f:
    json.dump(data, f)
