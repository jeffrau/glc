"""Ground-state properties for bilayer Kitaev model: dimer expansion study"""
import json

import glc

# The cell contains two rungs. Keep the energy and the direct correlation control separate.
data = {}
cell = glc.unit_cell([1, 0], [0, 1])
a, b, c, d = [cell.add_site([0, 0]) for _ in range(4)]
model = glc.model(cell, spin=0.5)
model.add_exchange(a, b, [0, 0], 1)
model.add_exchange(c, d, [0, 0], 1)
model.add_exchange(a, c, [0, 0], [[-1, 0, 0], [0, 0, 0], [0, 0, 0]])
model.add_exchange(a, c, [1, 0], [[0, 0, 0], [0, -1, 0], [0, 0, 0]])
model.add_exchange(a, c, [0, 1], [[0, 0, 0], [0, 0, 0], [0, 0, -1]])
model.add_exchange(b, d, [0, 0], [[-1, 0, 0], [0, 0, 0], [0, 0, 0]])
model.add_exchange(b, d, [1, 0], [[0, 0, 0], [0, -1, 0], [0, 0, 0]])
model.add_exchange(b, d, [0, 1], [[0, 0, 0], [0, 0, 0], [0, 0, -1]])
# Allow more than 100,000 clusters at this order.
# Batch equivalent supports together to reuse finite-cluster solutions.
limits = dict(max_clusters=3_000_000, worker_batch_size=64)
calc = glc.local_product(model, order=14, blocks=[[a, b], [c, d]], limits=limits)
# Distribute independent clusters across workers.
data['kitaev'] = calc.run(threads=3).to_dict()

cell = glc.unit_cell([1, 0], [0, 1])
a, b, c, d = [cell.add_site([0, 0]) for _ in range(4)]
model = glc.model(cell, spin=0.5)
model.add_exchange(a, b, [0, 0], 1)
model.add_exchange(c, d, [0, 0], 1)
model.add_exchange(a, c, [0, 0], [[-1, 0, 0], [0, 0, 0], [0, 0, 0]])
model.add_exchange(a, c, [1, 0], [[0, 0, 0], [0, -1, 0], [0, 0, 0]])
model.add_exchange(a, c, [0, 1], [[0, 0, 0], [0, 0, 0], [0, 0, -1]])
model.add_exchange(b, d, [0, 0], [[-1, 0, 0], [0, 0, 0], [0, 0, 0]])
model.add_exchange(b, d, [1, 0], [[0, 0, 0], [0, -1, 0], [0, 0, 0]])
model.add_exchange(b, d, [0, 1], [[0, 0, 0], [0, 0, 0], [0, 0, -1]])
# Allow more than 100,000 clusters at this order.
# Batch equivalent supports together to reuse finite-cluster solutions.
limits = dict(max_clusters=3_000_000, worker_batch_size=64)
calc = glc.local_product(model, order=6, blocks=[[a, b], [c, d]], limits=limits)
calc.add_static_structure_factor({"S0": glc.spin("x"), "S1": glc.spin("y"), "S2": glc.spin("z")}, pairs=[{'a': 0, 'b': 1, 'delta': [0, 0]}, {'a': 4, 'b': 5, 'delta': [0, 0]},
 {'a': 8, 'b': 9, 'delta': [0, 0]}])
# Distribute independent clusters across workers.
data['probe'] = calc.run(threads=3).to_dict()

with open("result.json", "w") as f:
    json.dump(data, f, allow_nan=False)
