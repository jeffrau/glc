"""Sykes, Gaunt, Roberts and Wyles, J. Phys. A 5, 640 (1972), Appendix.

Ising model on the cubic lattices, with energy -J for a parallel pair of neighbours,
    H = -J Σ_<ij> σ_i σ_j,  σ = ±1.
High-temperature series in K = J/kT for the susceptibility.
"""
import json
import glc
import glc.experimental as ex

# Two more orders than the highest power in the paper: 17 on sc, 15 on bcc and 12 on fcc.
# The extra two powers of K belong to the field.
lattices = {
    "sc_ising": (19, [1, 0, 0], [0, 1, 0], [0, 0, 1]),
    "bcc_ising": (17, [-1, 1, 1], [1, -1, 1], [1, 1, -1]),
    "fcc_ising": (14, [0, 1, 1], [1, 0, 1], [1, 1, 0]),
}
data = {}
for name, (order, *vectors) in lattices.items():
    cell = glc.unit_cell(*vectors)
    cell.add_site([0, 0, 0])
    model = glc.model(cell, spin=glc.classical_ising())
    model.add_exchange(glc.neighbours(cell), -1)

    calc = ex.renormalized_high_temperature(model, order=order, arithmetic="rational")
    calc.add_observable("spin", glc.spin("z"))
    chi = calc.run().susceptibility("spin").coefficients
    data[name] = [str(c) for c in chi[1:]]  # T χ

with open("result.json", "w") as f:
    json.dump(data, f)
