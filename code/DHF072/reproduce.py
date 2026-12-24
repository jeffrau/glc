"""Tests of magnetic Hamiltonians for CaV4O9"""
import json

import glc



cell = glc.unit_cell([1, 0], [0, 1])
a, b, c, d = [cell.add_site(x) for x in [[0.4, -0.2], [0.2, 0.4], [-0.4, 0.2], [-0.2, -0.4]]]
model = glc.model(cell, spin=0.5)
model.add_exchange(a, b, [0, 0], 1)
model.add_exchange(b, c, [0, 0], 1)
model.add_exchange(c, d, [0, 0], 1)
model.add_exchange(d, a, [0, 0], 1)
model.add_exchange(a, c, [1, 0], 1)
model.add_exchange(a, d, [1, 0], 1)
model.add_exchange(b, c, [1, 0], 1)
model.add_exchange(b, d, [0, 1], 1)
model.add_exchange(b, a, [0, 1], 1)
model.add_exchange(c, d, [0, 1], 1)
# Batch equivalent supports together to reuse finite-cluster solutions.
limits = dict(worker_batch_size=96)
calc = glc.local_product(model, order=5, blocks=[[a, b, c, d]], block_origins=[[0, 0]], symmetry=True, limits=limits)
calc.add_excitations()
# Distribute independent clusters across workers.
with open("result.json","w") as f:
    json.dump(calc.run(threads=3).to_dict(),f,allow_nan=False)
