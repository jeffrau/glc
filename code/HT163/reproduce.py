"""Spin-one XXZ chain. Separate the four coupling powers in Eq. (2)."""
from itertools import product
import json
import glc

sx, sy, sz = glc.spin_components()
cell = glc.unit_cell([1])
a = cell.add_site([0])
# J and h occur only in even powers. Fix D by homogeneity, then test two other D values.
grid = [0,.5,1,1.5]
runs = list(product(grid, grid, [-1.5,-1,-.5,0,.5,1,1.5], [1]))
data = []
for j,h,delta,d in runs + [(.75,-.25,.5,0), (-.5,.75,-1,-.5)]:
    model = glc.model(cell, spin=1, field=[0,0,h])
    model.set_onsite(a, d * sz**2)
    model.add_exchange(a,a,[1], [[j,0,0],[0,j,0],[0,0,delta]])
    calc = glc.high_temperature(model, order=6)  # −βW = log Z per site.
    r = calc.run(threads=1)
    data.append([j,h,delta,d,r.log_partition().coefficients])

with open("result.json", "w") as f:
    json.dump(data, f, allow_nan=False)
