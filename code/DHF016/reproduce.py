"""Dynamical structure factor for the alternating Heisenberg chain: A linked cluster calculation"""
import json

import glc

data = {}
cell = glc.unit_cell([1])
a, b = cell.add_site([0]), cell.add_site([0.5])
model = glc.model(cell, spin=0.5)
model.add_exchange(a, b, [0], 1)
model.add_exchange(b, a, [1], 1)
probe = {"sz": glc.spin("z")}
# The pair calculation stores two-triplet amplitudes and needs the larger workspace.
for name, order, gib in [("pair", 12, 48), ("single", 13, 18)]:
    size = 4*(order + 2)  # Midpoints for momentum averages, then π and 2π.
    q = [[(j + 0.5)/size] for j in range(size)] + [[0.5], [1]]
    calc = glc.local_product(model, order=order, blocks=[[a, b]], wave_storage="sparse",
                             limits=dict(max_local_workspace_bytes=gib * 1024**3))
    if name == "pair":
        calc.add_two_particle(momenta=q)
    else:
        calc.add_excitations(momenta=q)
    calc.add_dynamical_structure_factor(probe)
    calc.add_static_structure_factor(probe)
    data[name] = calc.run().to_dict()

with open("result.json", "w") as f:
    json.dump(data, f, allow_nan=False)
