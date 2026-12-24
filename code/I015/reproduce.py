"""Table I (preprint Table II). One-magnon hopping in the co-rotating spiral frame."""
import json
from math import cos, sin, sqrt
import glc

cell = glc.unit_cell([.5,sqrt(3)/2,0], [.5,-sqrt(3)/2,0], [0,0,3], dimension=2)
a = cell.add_site([0,0])
model = glc.model(cell, spin=0.5)
q = 1.64  # Pitch on each sloping bond in radians. J′ = 1.
# Eqs. (5)–(7). The horizontal bond turns by 2q. Only the sloping bonds have DM.
for shift, angle, j, d in [([1,1],2*q,2.92,0), ([1,0],q,1,.16), ([0,1],q,1,.16)]:
    c, s = j*cos(angle)-d*sin(angle), j*sin(angle)+d*cos(angle)
    model.add_exchange(a,a,shift,[[c,0,-s], [0,j,0], [s,0,c]])

# The local field t = 4 cancels at λ = 1. The constant in Eq. (9) cancels in the gap.
calc = glc.ising(model, axes=[[0,0,1]], auxiliary_field=4, order=8, algorithm="sites", symmetry=True)
calc.add_excitations()
result = calc.run(threads=10)
with open("result.json", "w") as f:
    json.dump(result.to_dict(), f, allow_nan=False)
