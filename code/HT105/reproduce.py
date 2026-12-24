"""Two exchange shells. Mixed susceptibilities through total degree four."""
import glc
import json
from math import sqrt

cells = {
    "sc": glc.unit_cell([1,0,0],[0,1,0],[0,0,1]),
    "bcc": glc.unit_cell([-1,1,1],[1,-1,1],[1,1,-1]),
    "fcc": glc.unit_cell([0,1,1],[1,0,1],[1,1,0]),
    "hcp": glc.unit_cell([1,0,0],[.5,sqrt(3)/2,0],[0,0,sqrt(8/3)],coordinates="fractional"),
}
data = {}
for name,cell in cells.items():
    cell.add_site([0,0,0])
    if name == "hcp":
        cell.add_site([1/3,1/3,.5])  # Ideal close packing
    first,second = glc.neighbours(cell),glc.neighbours(cell,shell=2)
    for a,b in [(1,0),(0,1),(1,1),(1,-1),(1,2),(1,3)]:
        m = glc.model(cell,spin=.5)
        if a:
            m.add_exchange(first,-2*a)
        if b:
            m.add_exchange(second,-2*b)
        c = glc.high_temperature(m,algorithm="abstract_graphs",order=6,arithmetic="rational")
        c.add_observable("z",glc.spin("z"))
        data[f"{name},{a},{b}"] = c.run(threads=1).to_dict()

with open("result.json","w") as f:
    json.dump(data,f,allow_nan=False)
