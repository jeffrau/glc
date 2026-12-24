"""Singh, Eq. (9). Expansion about the square-lattice Néel state."""
import glc
import json

cell = glc.unit_cell([1,0,0], [0,1,0], [0,0,2], dimension=2)
cell.add_site([0,0])
m = glc.model(cell, spin=0.5)
# Rotate sublattice B about x. The staggered moment becomes uniform.
m.add_exchange(glc.neighbours(cell), [[1,0,0],[0,-1,0],[0,0,-1]])
z = glc.ising(m, axes=[[0,0,1]], algorithm="sites", symmetry=True, order=10)
z.add_static_response(glc.spin("z"))
r = z.run(threads=1)
x = glc.ising(m, axes=[[0,0,1]], algorithm="sites", symmetry=True, order=7)
x.add_static_response(glc.spin("x"))
data = dict(energy=r.energy.coefficients, moment=r.static_response().energy_derivative.coefficients,
            chi=x.run(threads=1).static_response().susceptibility.coefficients)
with open("result.json","w") as f:
    json.dump(data,f,allow_nan=False)
