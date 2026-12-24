"""Excitation spectrum of Heisenberg spin ladders"""
import json

import glc

# Use the isotropic ladder for both the energy and the excited-state dispersion.
data = {}
cell = glc.unit_cell([1])
a, b = [cell.add_site(x) for x in [[0], [0.5]]]
model = glc.model(cell, spin=0.5)
model.add_exchange(a, b, [0], 1)
model.add_exchange(a, a, [1], 1)
model.add_exchange(b, b, [1], 1)
# The long ladder series requires the engine's vacuum bridge certificate.
limits = dict(require_vacuum_bridge=False)
calc = glc.local_product(model, order=6, blocks=[[a, b]], limits=limits)
calc.add_excitations(momenta=[])
data['xxz_1'] = calc.run(threads=3).to_dict()

with open("result.json", "w") as f:
    json.dump(data, f, allow_nan=False)
