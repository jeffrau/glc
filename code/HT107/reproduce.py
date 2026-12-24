"""Moriya. Local autocorrelation moments for the two bipartite lattices."""
import glc
import json

data = {}
for name,cell in [("sc",glc.unit_cell([0,1,1],[1,0,1],[1,1,0],coordinates="fractional")),
                  ("bcc",glc.unit_cell([1,0,0],[0,1,0],[0,0,1],coordinates="fractional"))]:
    cell.add_site([0,0,0])
    cell.add_site([.5,.5,.5])
    for s in (.5,1,2.5):
        m = glc.model(cell,spin=s)
        bonds = glc.neighbours(cell)
        m.add_exchange(bonds,1)
        # The first sublattice is the tail of every bond. The local torque is i[H,Sz].
        torque = glc.bond_operator(bonds,[[0,1,0],[-1,0,0],[0,0,0]])
        c = glc.high_temperature(m,order=3)
        c.add_static_structure_factor({"torque":torque})
        r = c.run(threads=1)
        cov = r.to_dict()["static_structure"]["covariance"]
        local = [row["coefficients"] for row in cov if not any(row["delta"])]
        data[f"{name},{s}"] = [r.energy.coefficients,local]

with open("result.json","w") as f:
    json.dump(data,f,allow_nan=False)
