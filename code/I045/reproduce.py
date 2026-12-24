"""Inputs to the finite and infinite diagram sums, Tables I–III."""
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
        zz = glc.bond_operator(bonds,[[0,0,0],[0,0,0],[0,0,-1]])  # Physical Sz Sz
        row = {}
        for key,probe in [("moment",glc.spin("z")),("bond",zz)]:
            c = glc.ising(m,axes=[[0,0,1]],algorithm="sites",symmetry=True,order=6)
            c.add_observable(key,probe)
            r = c.run(threads=1)
            row[key] = r.expectation(key).coefficients
        row["energy"] = r.energy.coefficients
        data[f"{name}_{s}"] = row

with open("result.json","w") as f:
    json.dump(data,f,allow_nan=False)
