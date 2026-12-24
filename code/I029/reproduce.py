"""Square XXZ antiferromagnet. Twist about y on bonds parallel to y."""
import glc
import json

cell = glc.unit_cell([1,0],[0,1])
a = cell.add_site([0,0])
link = cell.bond(a,a,[0,1])
# Rotate B about y. Both x and z change sign on one end of the bond.
current = glc.bond_operator([link],[[0,0,-1],[0,0,0],[1,0,0]])
contact = glc.bond_operator([link],[[1,0,0],[0,0,0],[0,0,1]])
data = {}
for s,n in [(.5,10),(1,6)]:
    m = glc.model(cell,spin=s)
    m.add_exchange(glc.neighbours(cell),[[-1,0,0],[0,1,0],[0,0,-1]])
    c = glc.ising(m,axes=[[0,0,1]],order=n,algorithm="sites",symmetry=True,limits=dict(max_clusters=5000000))
    c.add_static_response(current,kind="twist",contact=contact)
    r = c.run(threads=12)
    rho = r.static_response().stiffness

    # The uniform y field is unchanged by the sublattice rotation.
    f = glc.ising(m,axes=[[0,0,1]],order=n,algorithm="sites",symmetry=True,limits=dict(max_clusters=5000000))
    f.add_static_response(glc.spin("y"))
    chi = f.run(threads=12).static_response().susceptibility
    data[str(s)] = [rho.coefficients,(rho/chi).coefficients]

with open("result.json","w") as f:
    json.dump(data,f,allow_nan=False)
