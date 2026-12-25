"""Rimmer, Dalton and Wood, J. Phys. C 4, L4 (1971). Anisotropic Heisenberg model.

The interaction of two neighbours is
    -2J [Sᶻ_i Sᶻ_j + η (S⁺_i S⁻_j + S⁻_i S⁺_j)] = -2J SᶻSᶻ - 4Jη (SˣSˣ + SʸSʸ),
from the Ising model at η = 0 to the Heisenberg model at η = 1/2. J = 1.
Zero-field susceptibility along z per spin, in powers of β, on the chain and the square lattice.
"""
import json
import glc

cells = {
    "line": glc.unit_cell([1]),
    "square": glc.unit_cell([1, 0], [0, 1]),
}

data = {}
for lattice, cell in cells.items():
    cell.add_site([0, 0, 0])
    for S in [0.5, 1, 1.5, 2, 2.5] if lattice == "line" else [0.5, 1, 1.5]:
        for eta in [0, 0.125, 0.25, 0.375, 0.5]:
            model = glc.model(cell, spin=S)
            model.add_exchange(glc.neighbours(cell), [[-4*eta, 0, 0], [0, -4*eta, 0], [0, 0, -2]])
            # The field takes two of the seven powers of β. The paper has five powers of J.
            calc = glc.high_temperature(model, order=7, symmetry=True)
            calc.add_observable("z", glc.spin("z"))
            data[f"{lattice},{S},{eta}"] = calc.run().susceptibility("z").coefficients

with open("result.json", "w") as f:
    json.dump(data, f)
