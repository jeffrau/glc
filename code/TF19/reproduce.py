"""Toric code, pure h_z limit. One Ising pseudospin per star at fixed flux."""
import json
import glc

cell = glc.unit_cell([1,0],[0,1])
a = cell.add_site([0,0])
model = glc.model(cell, spin=0.5, field=[0,0,1])  # J = 1/2 multiplies σᶻ.
model.add_exchange(glc.neighbours(cell), [[-4,0,0],[0,0,0],[0,0,0]])
ground = glc.high_field(model, order=10, symmetry=True)
energy = ground.run(threads=1).energy_per_cell.coefficients
calc = glc.high_field(model, order=8, symmetry=True)
calc.add_excitations()
r = calc.run(threads=1)
data = dict(energy=energy, gamma=r.branches([0,0]))

with open("result.json", "w") as f:
    json.dump(data, f, allow_nan=False)
