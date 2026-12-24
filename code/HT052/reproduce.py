"""Commuting field along z on the FCC XY lattice."""
import glc
import json

cell = glc.unit_cell([0,1,1],[1,0,1],[1,1,0])
cell.add_site([0,0,0])
data = {}
for h in (0,1,-1,2):
    m = glc.model(cell,spin=.5,field=[0,0,h])
    m.add_exchange(glc.neighbours(cell),[[-2,0,0],[0,-2,0],[0,0,0]])
    # FCC supports exceed the default 100,000. Differentiate log Z once via E.
    c = glc.high_temperature(m,order=9 if h==0 else 8,symmetry=True,arithmetic="rational",
                             limits=dict(max_clusters=2_000_000))
    data[h] = c.run(threads=1).energy.coefficients_text
    # Equal-time fluctuations have a separate, more expensive displacement expansion.
    f = glc.high_temperature(m,order=5,limits=dict(max_clusters=2_000_000))
    f.add_static_structure_factor({"x":glc.spin([2,0,0])})
    data[f"Y{h}"] = f.run(threads=1).variance("x",momentum=[0,0,0]).coefficients

with open("result.json","w") as f:
    json.dump(data,f,allow_nan=False)
