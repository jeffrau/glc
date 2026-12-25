"""Joyce and Bowers, Proc. Phys. Soc. 89, 776 (1966), ninth susceptibility coefficients and Table 1.

Classical Heisenberg model on the cubic lattices,
    H = -2J Σ_<ij> S_i·S_j,  K = 2J/kT,  |S| = 1.
"""
import json
import glc
import glc.experimental as ex

# The heat capacity is tabulated through K^10, and through K^9 for fcc.
# The susceptibility needs two more orders than its highest power, K^9.
lattices = {
    "sc_heis": (11, [1, 0, 0], [0, 1, 0], [0, 0, 1]),
    "bcc_heis": (11, [-1, 1, 1], [1, -1, 1], [1, 1, -1]),
    "fcc_heis": (10, [0, 1, 1], [1, 0, 1], [1, 1, 0]),
}
data = {}
for name, (order, *vectors) in lattices.items():
    cell = glc.unit_cell(*vectors)
    cell.add_site([0, 0, 0])
    model = glc.model(cell, spin=glc.classical_heisenberg())
    model.add_exchange(glc.neighbours(cell), -1)  # Energy in units of 2J.

    calc = ex.renormalized_high_temperature(model, order=order, arithmetic="rational")
    calc.add_observable("Sx", glc.spin("x"))
    thermal = calc.run()
    data[name] = {"log Z": [str(c) for c in thermal.log_partition().coefficients],
                  "T chi": [str(c) for c in thermal.susceptibility("Sx").coefficients[1:]]}

with open("result.json", "w") as f:
    json.dump(data, f)
