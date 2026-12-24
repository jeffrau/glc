"""Quantum pyrochlore Heisenberg–DM model. Susceptibility matrix for E, T1 and A2."""
import json
from math import sqrt
import glc

cell = glc.unit_cell([0, 0.5, 0.5], [0.5, 0, 0.5], [0.5, 0.5, 0], coordinates="fractional")
for p in ([0, 0, 0], [0.5, 0, 0], [0, 0.5, 0], [0, 0, 0.5]):
    cell.add_site(p)

# Appendix A. Each source projects onto a unit vector at each site.
axes = [(1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1)]
modes = {
    "psi2": [(-x, -y, 2*z) for x, y, z in axes],
    "psi3": [(x, -y, 0) for x, y, z in axes],
    "T1xy": [(y, x, 0) for x, y, z in axes],
    "A2": axes,
}

def projection(x, y, z):
    # n·S in the global up, down basis.
    d = 2*sqrt(x*x+y*y+z*z)
    return [[z/d, (x-1j*y)/d], [(x+1j*y)/d, -z/d]]

data = {}
for j, d in [(1, 0), (0, -1), (1, -1)]:
    model = glc.model(cell, spin=0.5)
    for bond in glc.neighbours(cell):
        x, y, z = axes[bond.a.index]
        u, v, w = axes[bond.b.index]
        # D_ij = -D (n_i × n_j)/2 for the sign triples, so D_01 = D (0,-1,1).
        a, b, c = d*(z*v-y*w)/2, d*(x*w-z*u)/2, d*(y*u-x*v)/2
        model.add_exchange(bond, [[j, c, -b], [-c, j, a], [b, -a, j]])
    calc = glc.high_temperature(model, order=7)
    for name, directions in modes.items():
        calc.add_observable(name, glc.onsite([projection(*n) for n in directions]))
    result = calc.run(threads=12)
    data[f"{j}_{d}"] = [[s.coefficients for s in row] for row in result.susceptibility_tensor()]

with open("result.json", "w") as f:
    json.dump(data, f, allow_nan=False)
