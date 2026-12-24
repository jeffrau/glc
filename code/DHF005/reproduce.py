"""Spin-S bilayer Heisenberg models: Mean-field arguments and numerical calculations"""
import json

import glc

# The two layers have opposite signs within a rung. The wavevector alternates between rungs.
data = {}
cell = glc.unit_cell([1, 0], [0, 1])
a, b = [cell.add_site([0, 0]) for _ in range(2)]
for name, spin, order in [('dimer_bilayer_1', 0.5, 7), ('dimer_bilayer_2', 1, 7), ('dimer_bilayer_3', 1.5, 7),
 ('dimer_bilayer_4', 2, 7), ('dimer_bilayer_5', 2.5, 7), ('dimer_bilayer_6', 3, 7),
 ('dimer_bilayer_7', 3.5, 7), ('dimer_bilayer_8', 4, 7), ('bil9_dimer_bilayer_2', 1, 9)]:
    model = glc.model(cell, spin=spin)
    model.add_exchange(a, b, [0, 0], 1)
    model.add_exchange(a, a, [1, 0], 1)
    model.add_exchange(b, b, [1, 0], 1)
    model.add_exchange(a, a, [0, 1], 1)
    model.add_exchange(b, b, [0, 1], 1)
    # Allow more than 100,000 clusters at this order.
    # Batch equivalent supports together to reuse finite-cluster solutions.
    limits = dict(worker_batch_size=4096, max_clusters=3_000_000)
    calc = glc.local_product(model, order=order, blocks=[[a, b]], limits=limits)
    calc.add_excitations()
    calc.add_static_response(glc.spin("z", weights=[1, -1]), wavevector=[0.5, 0.5])
    # Distribute independent clusters across workers.
    data[name] = calc.run(threads=14).to_dict()

with open("result.json", "w") as f:
    json.dump(data, f, allow_nan=False)
