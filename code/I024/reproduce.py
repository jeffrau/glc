"""Spin-one antiferromagnet. The anisotropy parameter multiplies transverse exchange."""
import json
import glc
import glc.experimental as ex

# Rotating the down sublattice about y makes the Néel moment uniform.
cell = glc.unit_cell([1,0],[0,1])
cell.add_site([0,0])
m = glc.model(cell,spin=1)
m.add_exchange(glc.neighbours(cell),[[-1,0,0],[0,1,0],[0,0,-1]])
c = glc.ising(m,axes=[[0,0,1]],order=10,algorithm="sites",symmetry=True)
c.add_observable("M",glc.spin("z"))
r = c.run(threads=2)
c = glc.ising(m,axes=[[0,0,1]],order=7,algorithm="sites",symmetry=True)
c.add_static_response(glc.spin("y"))
chi = c.run(threads=2).static_response().susceptibility
data = {"ground":[r.expectation("M").coefficients,r.energy.coefficients,chi.coefficients]}

# B₁g contrast on the original two-sublattice cell, x bonds minus y bonds.
cell = glc.unit_cell([1,1],[1,-1],coordinates="fractional")
a,b = cell.add_site([0,0]),cell.add_site([.5,.5])
bonds = [cell.bond(a,b,d) for d in ([0,0],[-1,-1],[0,-1],[-1,0])]
m = glc.model(cell,spin=1)
m.add_exchange(bonds,1)
op = glc.bond_operator(bonds,tensors=[1,1,-1,-1])
c = glc.ising(m,axes=[[0,0,1],[0,0,-1]],order=5,algorithm="sites")
r = ex.frequency_moments(c,{"B1g":op},powers=range(3),threads=2)
data["raw"] = [r.frequency_moment("B1g",p,momentum=[0,0]).coefficients for p in range(3)]
with open("result.json","w") as f:
    json.dump(data,f,allow_nan=False)
