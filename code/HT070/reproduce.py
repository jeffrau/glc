"""Rushbrooke and Wood, Mol. Phys. 1, 257 (1958). Heisenberg ferromagnet on the bcc and fcc lattices.

    H = -2J Σ_<ij> S_i·S_j - gβ_B H Σ_i Sᶻ_i,  Eq. (1).
High-temperature series in J/kT through sixth order for the susceptibility per site at H = 0, with
S = 1/2, 1 and 3/2. ΣSᶻ commutes with the exchange, so kTχ/(gβ_B)² is the variance of ΣSᶻ.
"""
import json
import glc

lattices = {"bcc": glc.unit_cell([-1, 1, 1], [1, -1, 1], [1, 1, -1]),
            "fcc": glc.unit_cell([0, 1, 1], [1, 0, 1], [1, 1, 0])}

data = {}
for name, cell in lattices.items():
    cell.add_site([0, 0, 0])
    for S in [0.5, 1, 1.5]:
        model = glc.model(cell, spin=S)
        model.add_exchange(glc.neighbours(cell), -2)
        calc = glc.high_temperature(model, order=6, algorithm="abstract_graphs")
        calc.add_static_structure_factor({"Sz": glc.spin("z")})
        data[f"{name},{S}"] = calc.run().variance("Sz").coefficients

with open("result.json", "w") as f:
    json.dump(data, f)
