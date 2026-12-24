"""Uniform susceptibility of a layered Heisenberg antiferromagnet."""
import json
import glc

cell = glc.unit_cell([1,0,0],[0,1,0],[0,0,1])
a = cell.add_site([0,0,0])
data = {}
for j in (-2, 0, 2, 5):
    m = glc.model(cell,spin=2.5)
    m.add_exchange(a,a,[1,0,0],2)
    m.add_exchange(a,a,[0,1,0],2)
    if j:
        m.add_exchange(a,a,[0,0,1],2*j/5)
    c = glc.high_temperature(m,order=7,symmetry=True)  # Five exchange powers in the response.
    c.add_observable("z",glc.spin("z"))
    data[j] = c.run(threads=1).susceptibility("z").coefficients

with open("result.json","w") as f:
    json.dump(data,f,allow_nan=False)
