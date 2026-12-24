"""Fukumoto, Fig. 1. Two orthogonal dimers in a Shastry–Sutherland cell."""
import json
import glc

cell = glc.unit_cell([1,1,0], [-1,1,0], [0,0,3], dimension=2, coordinates="cartesian")
a, b = cell.add_site([0,-.5]), cell.add_site([0,.5])
c, d = cell.add_site([.5,0]), cell.add_site([1.5,0])
model = glc.model(cell, spin=0.5)
model.add_exchange(a, b, [0,0], 1)
model.add_exchange(c, d, [0,0], 1)
model.add_exchange(glc.neighbours(cell), 1)  # Eight weak links scaled by λ.

# Zero field retains all three triplet components on each dimer.
calc = glc.local_product(model, blocks=[[a,b],[c,d]], block_origins=[[0,0],[1,0]],
                         order=5, symmetry=True)
calc.add_two_particle()
result = calc.run(threads=1)

# Along Γ–X, (qx,0) maps to (qx,−qx)/(2π) in the cell basis.
# The published note after Eq. (10) also gives a splitting at (q,q). Use q = π/3.
q = [[.25,-.25], [1/6,-1/6], [1/3,0]]
# Start at two cells and let GLC grow the box. The one-triplet band is flat through order five.
poles = result.pair_bound_series(q, cutoff=2, mesh=4)
with open("result.json", "w") as f:
    json.dump(dict(series=result.to_dict(), poles=poles), f, allow_nan=False)
