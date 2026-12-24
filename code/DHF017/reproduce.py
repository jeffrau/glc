"""Alternating chain at λ = 0.27, total and exclusive one-triplon weights."""
import json
import glc

cell = glc.unit_cell([1])
a, b = cell.add_site([0]), cell.add_site([0.5])
model = glc.model(cell, spin=0.5)
model.add_exchange(a, b, [0], 1)
model.add_exchange(b, a, [1], 1)

# k d / π ranges from 0 to 2, with d the distance between dimer centers.
q = [[i/200] for i in range(201)]
z = {"zz": glc.spin("z")}
calc = glc.local_product(model, blocks=[[a, b]], order=11, wave_storage="sparse")
calc.add_excitations(momenta=q)
calc.add_dynamical_structure_factor(z)
calc.add_static_structure_factor(z, momenta=q)
data = calc.run(threads=2).to_dict()

with open("result.json", "w") as f:
    json.dump(data, f, allow_nan=False)
