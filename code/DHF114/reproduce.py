"""Fukumoto, Eqs. (2)–(20). Two polarized triplets on orthogonal dimers."""
import json
import glc

cell = glc.unit_cell([1,1,0], [-1,1,0], [0,0,3], dimension=2, coordinates="cartesian")
a, b = cell.add_site([0,-.5]), cell.add_site([0,.5])
c, d = cell.add_site([.5,0]), cell.add_site([1.5,0])
field = 0.25  # A field below the dimer gap selects the m = +1 triplet of Eq. (5).
model = glc.model(cell, spin=0.5, field=[0,0,field])
model.add_exchange(a, b, [0,0], 1)
model.add_exchange(c, d, [0,0], 1)
model.add_exchange(glc.neighbours(cell), 1)  # Eight weak links scaled by λ.

# At fixed magnetization the field shift cancels from the pair interaction.
calc = glc.local_product(model, blocks=[[a,b],[c,d]], block_origins=[[0,0],[1,0]],
                         order=4, symmetry=True)
calc.add_two_particle()
result = calc.run(threads=1)
with open("result.json", "w") as f:
    json.dump(dict(field=field, series=result.to_dict()), f, allow_nan=False)
