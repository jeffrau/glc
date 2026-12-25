"""Singh, Zheng, Hamer and Oitmaa, Phys. Rev. B 60, 7278 (1999), cond-mat/9904064.

Spin-1/2 J1-J2 model on the square lattice, each bond counted once, Eqs. (1) to (3),
    H = J1 Σ_<ij> S_i·S_j + J2 Σ_<<ij>> S_i·S_j,   J2 = J1/2,
expanded about separate four-spin plaquettes. Bonds inside a plaquette, two of them diagonals,
are kept in full and all others are multiplied by λ. Ground-state energy through λ⁷, singlet
and triplet excitations through λ³ and dimerization susceptibility through λ².
The paper prints the susceptibility to λ⁴. Here J1 = 1.
"""
import json
import glc

# One plaquette per cell. The cell is twice the lattice spacing.
cell = glc.unit_cell([1, 0], [0, 1])
plaquette = [cell.add_site(x) for x in ([0, 0], [1/2, 0], [1/2, 1/2], [0, 1/2])]
model = glc.model(cell, spin=0.5)
model.add_exchange(glc.neighbours(cell), 1)
model.add_exchange(glc.neighbours(cell, 2), 1/2)

def expansion(order):
    # At order seven there are more than the default limit of 100,000 clusters.
    return glc.local_product(model, blocks=[plaquette], order=order, symmetry=True,
                             limits={"max_clusters": 5_000_000})

data = {"energy": expansion(7).run(threads=8).energy_per_cell.coefficients}

# The lowest excitations of a plaquette at J2 = J1/2 are a singlet and a triplet, both at
# energy J1. Evaluate their bands on an 8 × 8 grid of momenta, in units of 2π over the cell.
calc = expansion(3)
calc.add_excitations()
grid = [[i/8, j/8] for i in range(8) for j in range(8)]
data["momenta"] = grid
data["singlet"], data["triplet"] = [], []
for point in calc.run().band_branches(grid):
    for branch in point["branches"]:
        name = {1: "singlet", 3: "triplet"}[branch["multiplicity"]]
        data[name].append(branch["energy"])

# Dimerization field, Eq. (12): S_r·S_{r+x} - S_r·S_{r+y} summed over all sites r.
a, b, c, d = plaquette
x_bonds = [cell.bond(a, b, [0, 0]), cell.bond(d, c, [0, 0]),
           cell.bond(b, a, [1, 0]), cell.bond(c, d, [1, 0])]
y_bonds = [cell.bond(a, d, [0, 0]), cell.bond(b, c, [0, 0]),
           cell.bond(d, a, [0, 1]), cell.bond(c, b, [0, 1])]
calc = expansion(2)
calc.add_static_response(glc.bond_operator(x_bonds + y_bonds, tensors=[1]*4 + [-1]*4))
data["chi_d"] = calc.run(threads=8).static_response().susceptibility.coefficients  # per spin

with open("result.json", "w") as f:
    json.dump(data, f)
