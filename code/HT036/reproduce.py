"""Spin-½ Heisenberg chain, Table I. Inputs to the three-site emptiness probability."""
import json

import glc

cell = glc.unit_cell([1])
a = cell.add_site([0])
model = glc.model(cell, spin=0.5)
model.add_exchange(a, a, [1], 1)
second = cell.bond(a, a, [2])
model.add_exchange(second, 0)  # Give the probe support without changing the Hamiltonian.
zz = glc.bond_operator([second], [[0, 0, 0], [0, 0, 0], [0, 0, 1]])
calc = glc.high_temperature(model, order=22, arithmetic="rational")  # One insertion leaves order twenty-one.
calc.add_observable("zz2", zz)
result = calc.run(threads=2)
data = dict(energy=result.energy.coefficients, zz2=result.expectation("zz2").coefficients)

with open("result.json", "w") as f:
    json.dump(data, f, indent=2, default=str, allow_nan=False)
