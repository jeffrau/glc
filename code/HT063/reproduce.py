"""Triangular Heisenberg AF. Equal-time correlations at the ordering wavevector."""
import glc
import json
from math import sqrt

cell = glc.unit_cell([1,0],[.5,sqrt(3)/2])
cell.add_site([0,0])
m = glc.model(cell,spin=.5)
m.add_exchange(glc.neighbours(cell),1)
# The two calculations have different graph costs. Each needs more than 100,000 clusters.
c = glc.high_temperature(m,order=7,limits=dict(max_clusters=2_000_000))
c.add_static_structure_factor({"z":glc.spin("z")},momenta=[[2/3,1/3]])
r = c.run(threads=1)
uniform = glc.high_temperature(m, order=11, arithmetic="rational", symmetry=True,
                            limits=dict(max_clusters=7_000_000))
uniform.add_observable("z", glc.spin("z"))
thermal = uniform.run(threads=6)
with open("result.json","w") as f:
    json.dump([r.to_dict()["static_structure"]["covariance"],
               dict(chi=thermal.susceptibility("z").coefficients,
                    energy=thermal.energy.coefficients)],f,default=str)
