"""Opechowski, Physica 4, 181 (1937), with errata in Physica 6, 1112 (1939).

Spin-1/2 Heisenberg magnet with exchange J between nearest neighbours, Eqs. (2) and (4),
    H = -(J/2) Σ_<kl> σ_k·σ_l - μH Σ_k σᶻ_k,
with σ the Pauli matrices and without the constant of Eq. (2). High-temperature series with
J = 1 for the energy and the susceptibility of σᶻ per atom on the two close-packed lattices, and
for the susceptibility on simple cubic and diamond.
"""
import json
from math import sqrt
import glc

fcc = [[0, 1, 1], [1, 0, 1], [1, 1, 0]]
# Primitive vectors, and positions of the atoms in units of them.
lattices = {
    "fcc":     (fcc, [[0, 0, 0]]),
    "hcp":     ([[1, 0, 0], [1/2, sqrt(3)/2, 0], [0, 0, sqrt(8/3)]], [[0, 0, 0], [1/3, 1/3, 1/2]]),
    "sc":      ([[1, 0, 0], [0, 1, 0], [0, 0, 1]], [[0, 0, 0]]),
    "diamond": (fcc, [[0, 0, 0], [1/4, 1/4, 1/4]]),
}
data = {}
for name, (vectors, positions) in lattices.items():
    cell = glc.unit_cell(*vectors, coordinates="fractional")
    for r in positions:
        cell.add_site(r)
    model = glc.model(cell, spin=0.5)
    model.add_exchange(glc.neighbours(cell), -2)  # σ_k·σ_l/2 = 2 S_k·S_l
    # The paper stops at β⁴ in χT. The order counts two more powers that belong to the field.
    calc = glc.high_temperature(model, order=6, arithmetic="rational", algorithm="abstract_graphs")
    calc.add_observable("sigma_z", glc.spin([0, 0, 2]))
    result = calc.run()
    data[name] = {"energy": result.energy.coefficients_text,
                  "susceptibility": result.susceptibility("sigma_z").coefficients_text}

with open("result.json", "w") as f:
    json.dump(data, f)
