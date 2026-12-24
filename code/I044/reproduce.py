"""Néel series for the energy and long-range order in Tables II and III."""
import glc
import json

cells = {
    "chain": glc.unit_cell([1]),
    "square": glc.unit_cell([1,0],[0,1]),
    "sc": glc.unit_cell([1,0,0],[0,1,0],[0,0,1]),
    "bcc": glc.unit_cell([-1,1,1],[1,-1,1],[1,1,-1]),
}
data = {}
for name,cell in cells.items():
    cell.add_site([0,0,0])
    bonds = glc.neighbours(cell)
    for s in (.5,1,1.5,2,2.5):
        m = glc.model(cell,spin=s)
        # A half turn about x on B makes the staggered moment uniform.
        m.add_exchange(bonds,[[1,0,0],[0,-1,0],[0,0,-1]])
        calc = glc.ising(m,axes=[[0,0,1]],algorithm="sites",symmetry=True,order=6)
        calc.add_observable("moment",glc.spin("z"))
        r = calc.run(threads=1)
        data[f"{name}_{s}"] = [r.energy.coefficients,r.expectation("moment").coefficients]

with open("result.json","w") as f:
    json.dump(data,f,allow_nan=False)
