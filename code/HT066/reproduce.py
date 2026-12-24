"""FCC hard-core hopping in Eq. (1), K = J/kT."""
import glc
import json

cell = glc.unit_cell([0,1,1],[1,0,1],[1,1,0])
cell.add_site([0,0,0])
m = glc.model(cell,spin=.5)
m.add_exchange(glc.neighbours(cell),[[-2,0,0],[0,-2,0],[0,0,0]])
# FCC graph enumeration above order eight exceeds the usual 100,000 representatives.
c = glc.high_temperature(m,order=9,arithmetic="rational",symmetry=True,limits=dict(max_clusters=6_000_000))
r = c.run(threads=1)
c = glc.high_temperature(m,order=7,symmetry=True,limits=dict(max_clusters=18000000))
c.add_cumulants({"x":glc.spin([2,0,0])},orders=[2])
y = c.run(threads=4).cumulant("x",2).coefficients
with open("result.json","w") as f:
    json.dump({"fcc": dict(C=r.heat_capacity().coefficients_text, Y=y)}, f)
