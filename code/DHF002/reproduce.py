"""Kitaev honeycomb antiferromagnet in a field: quantum phase diagram for general spin"""
import json
from math import sqrt

import glc

# A [111] field sets the energy scale. Opposite Sz weights select the A−B channel.
data = {}
cell = glc.unit_cell([sqrt(3)/2, 1.5, 0], [-sqrt(3)/2, 1.5, 0], [0, 0, 1], dimension=2, coordinates="fractional")
a, b = [cell.add_site(x) for x in [[0, 0], [0.3333333333333333, 0.3333333333333333]]]
for name, spin, order in [('weight4', 2, 6), ('weight3', 1.5, 6), ('weight2', 1, 6), ('weight1', 0.5, 8)]:
    model = glc.model(cell, spin=spin, field=[1/sqrt(3), 1/sqrt(3), 1/sqrt(3)])
    model.add_exchange(a, b, [0, 0], [[1, 0, 0], [0, 0, 0], [0, 0, 0]])
    model.add_exchange(a, b, [-1, 0], [[0, 0, 0], [0, 1, 0], [0, 0, 0]])
    model.add_exchange(a, b, [0, -1], [[0, 0, 0], [0, 0, 0], [0, 0, 1]])
    calc = glc.high_field(model, order=order, symmetry=True)
    calc.add_excitations(momenta=[[0, 0, 0]], evaluate_at=0.1)
    calc.add_dynamical_structure_factor({"Sz_AB": glc.spin("z", weights=[1, -1])})
    # Distribute independent clusters across workers.
    data[name] = calc.run(threads=4).to_dict()

cell = glc.unit_cell([sqrt(3)/2, 1.5, 0], [-sqrt(3)/2, 1.5, 0], [0, 0, 1], dimension=2, coordinates="fractional")
a, b = [cell.add_site(x) for x in [[0, 0], [0.3333333333333333, 0.3333333333333333]]]
for name, spin, order in [('energy4', 2, 7), ('energy3', 1.5, 7), ('energy2', 1, 8), ('energy1', 0.5, 9)]:
    model = glc.model(cell, spin=spin, field=[1/sqrt(3), 1/sqrt(3), 1/sqrt(3)])
    model.add_exchange(a, b, [0, 0], [[1, 0, 0], [0, 0, 0], [0, 0, 0]])
    model.add_exchange(a, b, [-1, 0], [[0, 0, 0], [0, 1, 0], [0, 0, 0]])
    model.add_exchange(a, b, [0, -1], [[0, 0, 0], [0, 0, 0], [0, 0, 1]])
    calc = glc.high_field(model, order=order, symmetry=True)
    # Distribute independent clusters across workers.
    data[name] = calc.run(threads=4).to_dict()

with open("result.json", "w") as f:
    json.dump(data, f, allow_nan=False)
