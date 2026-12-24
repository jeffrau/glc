"""Table I. J₂ on two axes and J₁ on one diagonal of the triangular magnet."""
import glc
import json

cell = glc.unit_cell([1,0],[0,1])
s = cell.add_site([0,0])
# Eleven directions span a homogeneous polynomial of degree ten. The last checks it.
grid = [(1,0),(0,1),(1,1),(1,-1),(1,2),(1,-2),(2,1),(2,-1),(1,3),(1,-3),(3,-1),(3,1)]
data = []
for a,b in grid:
    model = glc.model(cell, spin=.5)
    if a:
        model.add_exchange(s,s,[1,0],a)
        model.add_exchange(s,s,[0,1],a)
    if b:
        model.add_exchange(s,s,[1,-1],b)
    # Total Sz commutes with H, so its equal-time variance equals Tχ.
    calc = glc.high_temperature(model, order=10,
                                algorithm="abstract_graphs", limits=dict(max_clusters=4_000_000))
    calc.add_static_structure_factor({"z": glc.spin("z")})
    r = calc.run(threads=2)
    assert r["algorithm"] == "abstract_graphs"
    data.append([a,b,r.variance("z").coefficients])

with open("result.json","w") as f:
    json.dump(data, f, allow_nan=False)
