"""Square-lattice stiffness and transverse susceptibility about the Néel state."""
import glc
import json

cell = glc.unit_cell([1,1],[1,-1])
m = glc.model(cell)
a,b = m.add_spin(.5,[0,0]),m.add_spin(.5,[1,0])
for d in ([0,0],[-1,-1],[-1,0],[0,-1]):
    m.add_exchange(a,b,d,1)
axes = [[0,0,1],[0,0,-1]]
# Parallel x links, with the same orientation for the first twist derivative.
links = [cell.bond(a,b,[0,0]),cell.bond(b,a,[1,1])]
current = glc.bond_operator(links,[[0,0,1],[0,0,0],[-1,0,0]])
contact = glc.bond_operator(links,[[-1,0,0],[0,0,0],[0,0,-1]])
data = {}
for kind in ("twist","field"):
    # The order-ten square-lattice site expansion can exceed 100,000 supports.
    c = glc.ising(m,axes=axes,order=10,algorithm="sites",symmetry=True,limits=dict(max_clusters=5_000_000))
    if kind == "twist":
        c.add_static_response(current,kind="twist",contact=contact)
    else:
        c.add_static_response(glc.spin("x"))
    data[kind] = c.run(threads=2).to_dict()["series"]
with open("result.json","w") as f:
    json.dump(data,f,allow_nan=False)
