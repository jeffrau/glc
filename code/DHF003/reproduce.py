"""Dynamic structure factor of the antiferromagnetic Kitaev model in large magnetic fields"""
import json
from math import sqrt

import glc

# Measure Sz on A in both the one- and two-particle spectra.
data = {}
cell = glc.unit_cell([sqrt(3)/2, 1.5, 0], [-sqrt(3)/2, 1.5, 0], [0, 0, 1], dimension=2, coordinates="fractional")
a, b = [cell.add_site(x) for x in [[0, 0], [0.3333333333333333, 0.3333333333333333]]]
model = glc.model(cell, spin=0.5, field=[1/sqrt(3), 1/sqrt(3), 1/sqrt(3)])
model.add_exchange(a, b, [0, 0], [[1, 0, 0], [0, 0, 0], [0, 0, 0]])
model.add_exchange(a, b, [-1, 0], [[0, 0, 0], [0, 1, 0], [0, 0, 0]])
model.add_exchange(a, b, [0, -1], [[0, 0, 0], [0, 0, 0], [0, 0, 1]])
calc = glc.high_field(model, order=7)
calc.add_observable("Sz_A", glc.spin("z", site=a))
calc.add_two_particle(momenta=[[i/8, j/8, 0] for i in range(8) for j in range(8)], evaluate_at=0.1)
calc.add_dynamical_structure_factor({"Sz_A": glc.spin("z", site=a)})
data['kitaev_111'] = calc.run(threads=2).to_dict()

with open("result.json", "w") as f:
    json.dump(data, f, allow_nan=False)
