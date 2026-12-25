"""Brown, Phys. Rev. 104, 624 (1956). Heisenberg ferromagnet with spin 1/2 to 3.

    H = -2J Σ_<ij> S_i·S_j - gβH_0 Σ_i Sᶻ_i,
with β the Bohr magneton, as in Brown and Luttinger, Phys. Rev. 100, 685 (1955). High-temperature
series with J = 1 for the zero-field susceptibility of Sᶻ per atom, through order five in J/kT.
"""
import json
import glc

lattices = {
    "square": [[1, 0], [0, 1]],  # the paper's quadratic layer
    "sc":     [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
    "bcc":    [[-1, 1, 1], [1, -1, 1], [1, 1, -1]],
}
data = {}
for name, vectors in lattices.items():
    cell = glc.unit_cell(*vectors)
    cell.add_site([0]*len(vectors))
    for spin in [0.5, 1, 1.5, 2, 2.5, 3]:
        model = glc.model(cell, spin=spin)
        model.add_exchange(glc.neighbours(cell), -2)
        # The order counts two powers of 1/kT that belong to the field.
        # GLC's default algorithm exceeds its memory limit for S = 3 at this order.
        calc = glc.high_temperature(model, order=7, algorithm="abstract_graphs")
        calc.add_observable("Sz", glc.spin("z"))
        data[f"{name},{spin}"] = calc.run().susceptibility("Sz").coefficients

with open("result.json", "w") as f:
    json.dump(data, f)
