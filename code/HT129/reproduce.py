"""FCC sixth moment with spin normalization."""
import glc
import json

cell = glc.unit_cell([0,1,1],[1,0,1],[1,1,0])
cell.add_site([0,0,0])
m = glc.model(cell,spin=.5)
m.add_exchange(glc.neighbours(cell),-2)
c = glc.frequency_moments(m,order=6)
c.add_observable("z",glc.spin("z"))
r = c.run(threads=1)
data = {"space":r["frequency_moments"]["covariance"]}
for i,j,k in [(0,0,0),(1,0,0),(1,1,0),(1,1,1),(2,1,0),(3,0,0),(4,0,0)]:
    q = [(j+k)/8,(i+k)/8,(i+j)/8]  # Cartesian ka in units of π/4 to primitive r.l.u.
    data[f"{i}{j}{k}"] = r.frequency_moments("z",momentum=q)[6].real

with open("result.json","w") as f:
    json.dump(data,f,allow_nan=False)
