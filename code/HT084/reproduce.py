"""Table I. J₁ on square-lattice edges and J₂ on both diagonals."""
import glc
import json

cell = glc.unit_cell([1,0],[0,1])
cell.add_site([0,0])
# Eleven directions span a homogeneous polynomial of degree ten. The last checks it.
grid = [(1,0),(0,1),(1,1),(1,-1),(1,2),(1,-2),(2,1),(2,-1),(2,3),(2,-3),(3,1),(3,-1)]
data = []
for a,b in grid:
    model = glc.model(cell, spin=.5)
    if a:
        model.add_exchange(glc.neighbours(cell),a)
    if b:
        model.add_exchange(glc.neighbours(cell,2),b)
    # Two uniform spin insertions beyond degree nine. Two bond colours increase the graph count.
    calc = glc.high_temperature(model, order=11, arithmetic="rational",
                                algorithm="abstract_graphs", limits=dict(max_clusters=4_000_000))
    calc.add_observable("z", glc.spin("z"))
    r = calc.run(threads=4)
    assert r["algorithm"] == "abstract_graphs"
    data.append([a,b,r.susceptibility("z").coefficients_text[1:], r.energy.coefficients_text])

with open("result.json","w") as f:
    json.dump(data, f, allow_nan=False)
