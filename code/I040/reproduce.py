"""Square-lattice B1g Raman spectrum in units of J."""
import glc
import glc.experimental as ex
import json

cell = glc.unit_cell([1,1],[1,-1],coordinates="fractional")
a = cell.add_site([0,0])
b = cell.add_site([.5,.5])
# ±x and ±y from the up sublattice, each physical bond once.
links = [cell.bond(a,b,d) for d in ([0,0],[-1,-1],[0,-1],[-1,0])]
m = glc.model(cell,spin=.5)
m.add_exchange(links,1)
raman = glc.bond_operator(links,tensors=[1,1,-1,-1])
calc = glc.ising(m,axes=[[0,0,1],[0,0,-1]],order=6,algorithm="sites")
powers = range(4)  # Include the total intensity for normalization.
r = ex.frequency_moments(calc,{"B1g":raman},powers=powers,threads=2)
nearest = [r.frequency_moment("B1g",p,momentum=[0,0]).coefficients for p in powers]

# Zero diagonal exchange registers probe supports without changing the Hamiltonian.
# Each diagonal joins two spins on a single sublattice.
diag = [cell.bond(t,t,d) for t in [a,b] for d in [[1,0],[0,1]]]
m.add_exchange(diag,0)
ops = {"A1g":glc.bond_operator(diag,tensors=[1,1,1,1]),
       "B2g":glc.bond_operator(diag,tensors=[1,-1,1,-1])}
c = glc.ising(m,axes=[[0,0,1],[0,0,-1]],order=4,algorithm="abstract_graphs")
r = ex.frequency_moments(c,ops,powers=range(3),threads=2)
data = {k:[r.frequency_moment(k,p,momentum=[0,0]).coefficients for p in range(3)] for k in ops}
with open("result.json","w") as f:
    data["B1g"] = nearest
    json.dump(data,f,allow_nan=False)
