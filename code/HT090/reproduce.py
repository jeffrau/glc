"""Rushbrooke and Wood, Proc. Phys. Soc. A 68, 1161 (1955). Spin-1/2 ferromagnet on eight lattices.

    H = -(J/2) Σ_<ij> σ_i·σ_j - β Σ_i σ_i·H, Eq. (1),
with σ the Pauli matrices and β the Bohr magneton. High-temperature series with J = 1 for the
zero-field susceptibility and energy per site, through orders five and four in J/kT.
"""
import json
from math import sqrt
import glc

triangular = [[1, 0], [1/2, sqrt(3)/2]]
fcc = [[0, 1, 1], [1, 0, 1], [1, 1, 0]]
# Primitive vectors, and positions of the spins in units of them.
lattices = {
    "line":    ([[1]], [[0]]),
    "hc":      (triangular, [[0, 0], [1/3, 1/3]]),  # honeycomb
    "square":  ([[1, 0], [0, 1]], [[0, 0]]),
    "tri":     (triangular, [[0, 0]]),
    "diamond": (fcc, [[0, 0, 0], [1/4, 1/4, 1/4]]),
    "sc":      ([[1, 0, 0], [0, 1, 0], [0, 0, 1]], [[0, 0, 0]]),
    "bcc":     ([[-1, 1, 1], [1, -1, 1], [1, 1, -1]], [[0, 0, 0]]),
    "fcc":     (fcc, [[0, 0, 0]]),
}
data = {}
for name, (vectors, positions) in lattices.items():
    cell = glc.unit_cell(*vectors, coordinates="fractional")
    for r in positions:
        cell.add_site(r)
    model = glc.model(cell, spin=0.5)
    model.add_exchange(glc.neighbours(cell), -2)  # σ_i·σ_j/2 = 2 S_i·S_j
    # The order counts two powers of 1/kT that belong to the field.
    calc = glc.high_temperature(model, order=7, arithmetic="rational", algorithm="abstract_graphs")
    calc.add_observable("Sz", glc.spin("z"))
    result = calc.run()
    data[name] = {"susceptibility": result.susceptibility("Sz").coefficients_text,
                  "energy": result.energy.coefficients_text}

with open("result.json", "w") as f:
    json.dump(data, f)
