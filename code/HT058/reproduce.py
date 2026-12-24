"""Isolated XY clusters needed for the FCC gas through third order in activity."""
import json, glc

data = {}
for name,n,edges in [("pair",2,[(0,1)]), ("path",3,[(0,1),(1,2)]),
                     ("triangle",3,[(0,1),(1,2),(0,2)])]:
    cell = glc.unit_cell([5])
    s = [cell.add_site([i]) for i in range(n)]
    m = glc.model(cell,spin=.5)
    for i,j in edges:
        m.add_exchange(s[i],s[j],[0],[[-2,0,0],[0,-2,0],[0,0,0]])
    c = glc.nlce(m,order=n,betas=[2.21/i for i in range(10,2,-1)])
    c.add_static_structure_factor({"x":glc.spin([2,0,0])},momenta=[[0]])
    r = c.run(threads=1)
    data[name] = [r.log_partition().values[-1],r.variance("x",momentum=[0]).values[-1]]
with open("result.json","w") as f:
    json.dump(data,f,allow_nan=False)
