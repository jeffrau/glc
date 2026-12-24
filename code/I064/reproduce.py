"""XXZ chain, β = Jxy/Jz. Jz = 2J in Walker’s normalization."""
import json
import glc

cell = glc.unit_cell([2])
a, b = cell.add_site([0]), cell.add_site([1])
chain = glc.model(cell, spin=.5)
links = glc.neighbours(cell)
chain.add_exchange(links, 1)
c = glc.ising(chain, axes=[[0,0,1],[0,0,-1]], order=14, algorithm="sites", arithmetic="rational")
c.add_observable("zz", glc.bond_operator(links, [[0,0,0],[0,0,0],[0,0,1]]))
r = c.run(threads=2)
c = glc.ising(chain, axes=[[0,0,1],[0,0,-1]], order=6, algorithm="sites", arithmetic="rational")
c.add_observable("M", glc.spin("z", weights=[1,-1]))
s = c.run(threads=2)
data = {"E": r.energy.coefficients, "zz": r.expectation("zz").coefficients,
        "M": s.expectation("M").coefficients}
with open("result.json","w") as f:
    json.dump(data, f, default=str)
