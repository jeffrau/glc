"""Infinite-temperature current moments from the density continuity equation."""
import glc, json

cell = glc.unit_cell([1,0],[0,1])
cell.add_site([0,0])
m = glc.model(cell, spin=.5)
m.add_exchange(glc.neighbours(cell), [[-4,0,0],[0,-4,0],[0,0,0]])
c = glc.frequency_moments(m, order=8)
c.add_observable("z", glc.spin("z"))
r = c.run(threads=1)
with open("result.json","w") as f:
    json.dump(r["frequency_moments"]["covariance"], f, allow_nan=False)
