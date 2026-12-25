"""McKenzie, Domb and Hunter, J. Phys. A 15, 3899 (1982), Eq. (11).

Classical Heisenberg model on the cubic lattices,
    H = -J Σ_<ij> S_i·S_j,  K = J/kT,  |S| = 1.
"""
import json
import glc
import glc.experimental as ex

# Two more orders than the highest power of K in the susceptibility:
# K^12 on sc and fcc, K^11 on bcc.
lattices = {
    "sc_heis": (14, [1, 0, 0], [0, 1, 0], [0, 0, 1]),
    "bcc_heis": (13, [-1, 1, 1], [1, -1, 1], [1, 1, -1]),
    "fcc_heis": (14, [0, 1, 1], [1, 0, 1], [1, 1, 0]),
}
data = {}
for name, (order, *vectors) in lattices.items():
    cell = glc.unit_cell(*vectors)
    cell.add_site([0, 0, 0])
    model = glc.model(cell, spin=glc.classical_heisenberg())
    model.add_exchange(glc.neighbours(cell), -1)

    calc = ex.renormalized_high_temperature(model, order=order, arithmetic="rational")
    calc.add_observable("Sx", glc.spin("x"))
    chi = calc.run(threads=8).susceptibility("Sx").coefficients
    data[name] = [str(c) for c in chi[1:]]  # T χ

with open("result.json", "w") as f:
    json.dump(data, f)
