"""S=1/2 alternating chain using multiprecision methods"""
import json

import glc

# Take the intradimer exchange as one. The weak bond connects neighboring dimers.
data = {}
cell = glc.unit_cell([1])
a, b = [cell.add_site(x) for x in [[0], [0.5]]]
model = glc.model(cell, spin=0.5)
model.add_exchange(glc.neighbours(cell), 1)
# Sparse waves limit storage for the excited-state amplitudes.
# Keep the original memory allowance for the local wave functions.
limits = dict(max_local_workspace_bytes=18 * 1024**3)
calc = glc.local_product(model, order=13, blocks=[[a, b]], wave_storage="sparse", limits=limits)
calc.add_excitations(momenta=[[(j + 0.5)/60] for j in range(60)] + [[0.5], [1]])
calc.add_dynamical_structure_factor({"S0": glc.spin("z")})
calc.add_static_structure_factor({"S0": glc.spin("z")})
data['input'] = calc.run().to_dict()

with open("result.json", "w") as f:
    json.dump(data, f, allow_nan=False)
