"""Uniform in-plane response of easy-plane spin-one ferromagnets."""
import glc
import json
from math import sqrt

sx, sy, sz = glc.spin_components()
fcc = glc.unit_cell([0,1,1],[1,0,1],[1,1,0])
tr = glc.unit_cell([1,0],[.5,sqrt(3)/2])
data = {}
for name,cell,z in [("fcc",fcc,12),("tr",tr,6)]:
    a = cell.add_site([0,0,0])
    m = glc.model(cell,spin=1)
    m.set_onsite(a, sz**2)  # D = 1 selects the m = 0 vacuum.
    # Eq. (1) counts both directions. Set the row sum J(0) to one.
    m.add_exchange(glc.neighbours(cell),-2/z)
    c = glc.local_product(m,order=5,symmetry=True)
    c.add_static_response(glc.spin("x"))
    data[name] = c.run(threads=1).static_response().susceptibility.coefficients

with open("result.json","w") as f:
    json.dump(data,f,allow_nan=False)
