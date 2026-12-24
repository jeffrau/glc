import glc, json
from math import sqrt

with open("kagome.json") as f:
    g = json.load(f)
cell = glc.unit_cell([2,0], [1,sqrt(3)], coordinates="fractional")
m = glc.model(cell)
a,b,c = s = [m.add_spin(.5,r) for r in [[0,0],[.5,0],[0,.5]]]
for i,j,d in g["links"]:
    m.add_exchange(s[i],s[j],d,1.)
triangles = glc.units([[a,b,c],[a,b.at([-1,0]),c.at([0,-1])]])
calc = glc.nlce(m, expansion=triangles, order=7, temperatures=g["T"], arithmetic="double")
calc.add_static_structure_factor({"z":glc.spin("z")})
pairs = calc.run(threads=1).to_dict()["increments"]

# The time derivative of Sᶻ is the signed sum of incident bond currents.
current = [[0,1,0],[-1,0,0],[0,0,0]]
data = {}
for name,graph in g["graphs"].items():
    m = glc.model(glc.unit_cell([1,0],[.5,sqrt(3)/2],coordinates="fractional"))
    s = [m.add_spin(.5,r) for r in graph["basis"]]
    links = [m.add_exchange(s[i],s[j],d,1.).bond for i,j,d in graph["links"]]
    calc = glc.nlce(m, expansion=glc.cells(), order=1, temperatures=g["T"], arithmetic="double")
    calc.add_static_structure_factor({"j":glc.bond_operator(links,tensors=[current]*len(links))})
    data[name] = calc.run(threads=1).to_dict()["increments"][0]
with open("result.json","w") as f:
    json.dump([pairs,data],f)
