"""Zheng, Oitmaa and Hamer, Phys. Rev. B 75, 184418 (2007), Table I.

Spin-1/2 antiferromagnet on the union jack lattice in the canted phase, at α = J2/J1 = 1,
    H = J1 Σ_nn S_i·S_j + J2 Σ_diagonal S_i·S_j.
Neighbours of the square lattice are coupled by J1 = 1. The diagonal bonds join sites of
the A sublattice only. In the reference state of Fig. 2 the B spins point up, and the A1
and A2 spins point down, tilted by θ = 0.592 to either side.

In local axes along these directions, H0 is the Ising part of H plus a field t = 1 that
favours the reference state, Eq. (29). The rest, V of Eq. (30), also removes the field.
Magnon energies for H = H0 + λV to order λ⁸. The paper goes to λ⁹.

Table I does not agree with this Hamiltonian. The calculation is therefore repeated without
the terms of V in sin θ and sin 2θ, to show what the table contains.
"""
import json
from math import sin, cos
import glc

alpha, theta, t = 1, 0.592, 1

cell = glc.unit_cell([2, 0], [0, 2])
A = [cell.add_site(r) for r in ([0, 0], [1, 1])]  # A1 and A2
B = [cell.add_site(r) for r in ([1, 0], [0, 1])]
model = glc.model(cell, spin=0.5)
model.add_exchange(glc.neighbours(cell), 1)
model.add_exchange([bond for bond in glc.neighbours(cell, shell=2) if bond.a in A], alpha)

axes = [[sin(theta), 0, -cos(theta)], [-sin(theta), 0, -cos(theta)], [0, 0, 1], [0, 0, 1]]
# There are over 100,000 clusters. max_clusters adds a count limit to the workspace budget.
calc = glc.ising(model, axes=axes, order=8, algorithm="sites", symmetry=True,
                 auxiliary_field=t, limits={"max_clusters": 4_000_000})
calc.add_excitations()
result = calc.run(threads=8)

# This cell has four spins, so (0, 0) and (π, 0) of the paper both lie at zero momentum.
# The four branches there come in the order A at (π, 0), A at (0, 0), B at (0, 0) and
# B at (π, 0). The α boson lives on the A sublattice and the β boson on B.
branches = result.band_branches([[0, 0]])[0]["branches"]
data = {"alpha": branches[0]["energy"],  # at (π, 0)
        "beta": branches[2]["energy"]}   # at (0, 0)

# Eqs. (29) and (30) without the sine terms, in the local axes of the paper. A1 and A2 are
# then equivalent, so one A and one B spin make up the unit cell.
cell = glc.unit_cell([1, 1], [1, -1])
A, B = cell.add_site([0, 0]), cell.add_site([1, 0])
model = glc.model(cell, spin=0.5)
c1, c2 = cos(theta), cos(2*theta)
model.add_exchange(glc.neighbours(cell), [[-c1, 0, 0], [0, 1, 0], [0, 0, -c1]])
model.add_exchange([bond for bond in glc.neighbours(cell, shell=2) if bond.a == A],
                   [[alpha*c2, 0, 0], [0, alpha, 0], [0, 0, alpha*c2]])
calc = glc.ising(model, axes=[[0, 0, 1], [0, 0, 1]], order=8, algorithm="sites",
                 symmetry=True, auxiliary_field=t, limits={"max_clusters": 4_000_000})
calc.add_excitations()
bands = calc.run(threads=8).band_branches([[1/2, 1/2], [0, 0]])  # (π, 0) and (0, 0)
data["without sine terms"] = {"alpha": bands[0]["branches"][0]["energy"],
                              "beta": bands[1]["branches"][1]["energy"]}

with open("result.json", "w") as f:
    json.dump(data, f)
