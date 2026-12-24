"""Bound States and Field-Polarized Haldane Modes in a Quantum Spin Ladder"""
import json

import glc

# The ladder bound state requires the two-triplet sector above the rung singlets.
data = {}
cell = glc.unit_cell([1])
a, b = [cell.add_site([0]) for _ in range(2)]
model = glc.model(cell, spin=0.5)
model.add_exchange(a, b, [0], 1)
model.add_exchange(a, a, [1], 1)
model.add_exchange(b, b, [1], 1)
calc = glc.local_product(model, order=3, blocks=[[a, b]])
calc.add_two_particle()
data['ladder'] = calc.run(threads=3).to_dict()

with open("result.json", "w") as f:
    json.dump(data, f, allow_nan=False)
