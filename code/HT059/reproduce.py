"""Two-dimensional XY heat series and the triangular fluctuation at unit filling."""
import glc
import json
from math import sqrt

sq = glc.unit_cell([1,0],[0,1])
tri = glc.unit_cell([1,0],[.5,sqrt(3)/2])
data = {}
for name,cell,n in [("sq",sq,6),("tri",tri,7)]:
    cell.add_site([0]*2)
    m = glc.model(cell,spin=.5)
    m.add_exchange(glc.neighbours(cell),[[-2,0,0],[0,-2,0],[0,0,0]])
    # Displacement-resolved correlations exceed 100,000 translated graphs.
    c = glc.high_temperature(m,order=n,limits=dict(max_clusters=8_000_000))
    c.add_static_structure_factor({"x":glc.spin([2,0,0])})  # Pauli normalization
    r = c.run(threads=1)
    data[name] = [r.energy.coefficients,r.variance("x",momentum=[0,0]).coefficients]

c = glc.nlce(m, order=7, betas=[.65], symmetry=True)
c.add_static_structure_factor({"x":glc.spin([2,0,0])},momenta=[[0,0]])
r = c.run(threads=4)
data["density"] = [a[0] for a in r.variance("x",momentum=[0,0]).increments]
with open("result.json","w") as f:
    json.dump(data,f,allow_nan=False)
