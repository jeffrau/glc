"""Fukumoto, J. Phys. Soc. Jpn. 69, 2755 (2000). Spin-1/2 Shastry-Sutherland model, Eq. (1),

    H = Σ_<ij> S_i·S_j + λ Σ_<<ij>> S_i·S_j,
with the first sum over the bonds inside the dimers and the second over the next-nearest
neighbours, on orthogonal dimers. Energies of one and of two triplet dimers through order 5 in λ.
"""
import json
import numpy as np
import glc

# The dimers form a square lattice of unit spacing, along e_x and e_y. A vertical dimer is centred
# at (0, 0) and a horizontal one at (1, 0).
a1, a2 = [1, 1], [-1, 1]
cell = glc.unit_cell(a1, a2)
vertical = [cell.add_site([0, -1/2]), cell.add_site([0, 1/2])]
horizontal = [cell.add_site([1/2, 0]), cell.add_site([3/2, 0])]
model = glc.model(cell, spin=0.5)
for dimer in (vertical, horizontal):
    model.add_exchange(*dimer, [0, 0], 1)
model.add_exchange(glc.neighbours(cell), 1)  # λ, between spins 1/√2 apart

# Exchange inside a dimer is the unperturbed part. The rest is multiplied by λ.
calc = glc.local_product(model, blocks=[vertical, horizontal], order=5, symmetry=True)
calc.add_two_particle()
result = calc.run(threads=8)

def real(series):
    return [c.real for c in series]

# One triplet does not hop at these orders, so this is its energy.
data = {"energy": result.energy.coefficients, "triplet": real(result.hopping[0, 0, (0, 0, 0)])}

# Interaction of two triplets that stay where they are, in the same states. One is on the vertical
# dimer at (0, 0). The first neighbour (1n) is the horizontal dimer at (1, 0), and the third
# neighbour (3n) the vertical dimer at (2, 0) = a1 - a2.
states = [(flavor["site_index"],
           result["local_frames"][flavor["site_index"]]["magnetic_number"][flavor["local_level"]])
          for flavor in result["excitation_flavors"]]  # dimer in the cell and Sᶻ
for name, dimers, cells in [("1n", (0, 1), (0, 0, 0)), ("3n", (0, 0), (1, -1, 0))]:
    data[name] = []  # [total Sᶻ, series]
    for (after, before, shift), series in result.two_particle.interaction.items():
        (dimer1, m1), (dimer2, m2) = states[before[0]], states[before[1]]
        if after == before and not any(shift) and (dimer1, dimer2) == dimers and before[2] == cells:
            data[name].append([m1 + m2, real(series)])

# Bound pairs at total momentum q = (qx, qy). GLC takes q·a1/2π and q·a2/2π. The triplets move only
# together, so the pairs are small, and the search can start from a small box and a coarse mesh.
data["pairs"] = {}
momenta = {"pi/2": [np.pi/2, 0], "pi/3": [np.pi/3, 0], "Sigma": [np.pi/3, np.pi/3]}
points = result.pair_bound_series([[np.dot(q, a)/(2*np.pi) for a in (a1, a2)]
                                   for q in momenta.values()], cutoff=2, mesh=4)
for name, point in zip(momenta, points):
    data["pairs"][name] = [[pole.multiplicity, pole.energy.coefficients]
                           for pole in point.bound_states]

with open("result.json", "w") as f:
    json.dump(data, f)
