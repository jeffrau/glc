"""Integrated one- and two-triplon intensity of the local spin on an alternating chain."""
import json
import glc

cell = glc.unit_cell([1])
a, b = cell.add_site([0]), cell.add_site([0.5])
model = glc.model(cell, spin=0.5)
# The intradimer bond belongs to the block. The translated bond carries λ.
links = [cell.bond(a, b, [0]), cell.bond(b, a, [1])]
model.add_exchange(links, 1)

# More momenta than twice the largest hopping range isolate the onsite term.
q = [[i/32] for i in range(32)]
calc = glc.local_product(model, blocks=[[a, b]], order=7)
calc.add_two_particle(momenta=q)
calc.add_dynamical_structure_factor({"left": glc.spin("z", site=a)})
data = calc.run(threads=3).to_dict()

with open("result.json", "w") as f:
    json.dump(data, f, allow_nan=False)
