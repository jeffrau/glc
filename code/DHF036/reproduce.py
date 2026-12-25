"""Knetter, Bühler, Müller-Hartmann and Uhrig, Phys. Rev. Lett. 85, 3958 (2000).

Spin-1/2 Shastry-Sutherland model, Eq. (1),
    H = J1 Σ_dimers S_i·S_j + J2 Σ_<ij> S_i·S_j,
where J2 joins each spin to its four nearest neighbours on the orthogonal dimers. Energies
of two triplets that start on neighbouring dimers, through order 3 in x = J2/J1, with J1 = 1.
"""
import json
import glc

# Horizontal dimer from (0, 0) to (1, 0) and vertical dimer from (1.5, -0.5) to (1.5, 0.5).
# The nearest neighbours in space, at distance 1/√2, belong to orthogonal dimers.
cell = glc.unit_cell([2, 0, 0], [1, 1, 0], [0, 0, 3], dimension=2, coordinates="fractional")
a, b, c, d = [cell.add_site(r) for r in ([0, 0], [0.5, 0], [0.5, 0.5], [1, -0.5])]
model = glc.model(cell, spin=0.5)
model.add_exchange(a, b, [0, 0], 1)
model.add_exchange(c, d, [0, 0], 1)
model.add_exchange(glc.neighbours(cell), 1)

calc = glc.local_product(model, blocks=[[a, b], [c, d]], order=3, symmetry=True)
calc.add_two_particle()
result = calc.run(threads=8)

# Three total momenta, in units of the reciprocal lattice vectors. In the paper's units
# (dimer spacing 1) they are k = (0, 0), (π/4, -π/4) and (π/2, π/2).
data = []
for point in result.pair_bound_series([[0, 0], [0.25, 0], [0.5, -0.5]]):
    data.append([[pole.multiplicity, pole.energy.coefficients] for pole in point.poles])

with open("result.json", "w") as f:
    json.dump(data, f)
