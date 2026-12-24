"""Dynamical Structure Factors for Dimerized Spin Systems"""
import json

import glc

# Vary the coupling between dimers to separate the intensity harmonics.
data = {}
cell = glc.unit_cell([1])
a, b = [cell.add_site(x) for x in [[0], [0, 0.5]]]
model = glc.model(cell, spin=0.5)
model.add_exchange(a, b, [0], 1)
model.add_exchange(b, a, [1], 1)
calc = glc.local_product(model, order=4, blocks=[[a, b]])
calc.add_excitations(momenta=[[i/12, j/2, 0] for i in range(12) for j in range(4)])
calc.add_dynamical_structure_factor({"spin": glc.spin("z")})
data['weights0'] = calc.run().to_dict()

cell = glc.unit_cell([1])
a, b = [cell.add_site(x) for x in [[0], [0, 0.5]]]
model = glc.model(cell, spin=0.5)
model.add_exchange(a, b, [0], 1)
model.add_exchange(b, a, [1], 1)
# Compare with the unpruned finite basis in this control calculation.
limits = dict(compact_states=False, selection_rules=False, split_components=False, local_graphs=False)
calc = glc.local_product(model, order=4, blocks=[[a, b]], limits=limits)
calc.add_excitations(momenta=[[i/16, j/2, 0] for i in range(16) for j in range(4)])
calc.add_dynamical_structure_factor({"spin": glc.spin("x")})
data['weights1'] = calc.run().to_dict()

cell = glc.unit_cell([1])
a, b = [cell.add_site(x) for x in [[0], [0, 0.5]]]
model = glc.model(cell, spin=0.5)
model.add_exchange(a, b, [0], 1)
model.add_exchange(b, a, [1], 1)
# Sparse waves limit storage for the excited-state amplitudes.
calc = glc.local_product(model, order=10, blocks=[[a, b]], wave_storage="sparse")
calc.add_excitations(momenta=[[4*i/749, 8*i/749*s, 0] for s in (0.5, 2/3) for i in range(750)])
calc.add_dynamical_structure_factor({"spin": glc.spin("z")})
# Distribute independent clusters across workers.
data['curves'] = calc.run(threads=6).to_dict()

with open("result.json", "w") as f:
    json.dump(data, f, allow_nan=False)
