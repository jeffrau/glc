"""Magnetic excitation spectrum of dimerized antiferromagnetic chains"""
import json

import glc

# Retain the one-triplet pole and its residue on both momentum grids.
data = {}
cell = glc.unit_cell([1])
a, b = [cell.add_site(x) for x in [[0], [0.5]]]
model = glc.model(cell, spin=0.5)
model.add_exchange(glc.neighbours(cell), 1)
calc = glc.local_product(model, order=2, blocks=[[a, b]])
calc.add_two_particle(momenta=[[2*k/12] for k in range(12)])
calc.add_dynamical_structure_factor({"spin": glc.spin("z")})
calc.add_static_structure_factor({"spin": glc.spin("z")}, momenta=[[2*k/12] for k in range(12)])
data['residue0_0'] = calc.run(threads=3).to_dict()

cell = glc.unit_cell([1])
a, b = [cell.add_site(x) for x in [[0], [0.5]]]
for name, j in [('residue0_1', 0.25), ('residue0_2', 0.5)]:
    model = glc.model(cell, spin=0.5)
    model.add_exchange(a, b, [0], 1)
    model.add_exchange(b, a, [1], 1)
    model.add_exchange(a, a, [1], j)
    model.add_exchange(b, b, [1], j)
    calc = glc.local_product(model, order=2, blocks=[[a, b]])
    calc.add_two_particle(momenta=[[2*k/12] for k in range(12)])
    calc.add_dynamical_structure_factor({"spin": glc.spin("z")})
    calc.add_static_structure_factor({"spin": glc.spin("z")}, momenta=[[2*k/12] for k in range(12)])
    data[name] = calc.run(threads=3).to_dict()

cell = glc.unit_cell([1])
a, b = [cell.add_site(x) for x in [[0], [0.5]]]
model = glc.model(cell, spin=0.5)
model.add_exchange(glc.neighbours(cell), 1)
# Compare with the unpruned finite basis in this control calculation.
limits = dict(compact_states=False, selection_rules=False, split_components=False, local_graphs=False)
calc = glc.local_product(model, order=2, blocks=[[a, b]], limits=limits)
calc.add_two_particle(momenta=[[2*k/16] for k in range(16)])
calc.add_dynamical_structure_factor({"spin": glc.spin("x")})
calc.add_static_structure_factor({"spin": glc.spin("x")}, momenta=[[2*k/16] for k in range(16)])
data['residue1_0'] = calc.run(threads=3).to_dict()

cell = glc.unit_cell([1])
a, b = [cell.add_site(x) for x in [[0], [0.5]]]
for name, j in [('residue1_1', 0.25), ('residue1_2', 0.5)]:
    model = glc.model(cell, spin=0.5)
    model.add_exchange(a, b, [0], 1)
    model.add_exchange(b, a, [1], 1)
    model.add_exchange(a, a, [1], j)
    model.add_exchange(b, b, [1], j)
    # Compare with the unpruned finite basis in this control calculation.
    limits = dict(compact_states=False, selection_rules=False, split_components=False, local_graphs=False)
    calc = glc.local_product(model, order=2, blocks=[[a, b]], limits=limits)
    calc.add_two_particle(momenta=[[2*k/16] for k in range(16)])
    calc.add_dynamical_structure_factor({"spin": glc.spin("x")})
    calc.add_static_structure_factor({"spin": glc.spin("x")}, momenta=[[2*k/16] for k in range(16)])
    data[name] = calc.run(threads=3).to_dict()

with open("result.json", "w") as f:
    json.dump(data, f, allow_nan=False)
