"""Sirker, Zheng, Sushkov and Oitmaa, Phys. Rev. B 73, 184420 (2006), Table I.

Spin-1/2 J1-J2 antiferromagnet on the square lattice, Eq. (1),
    H = J1 Σ_nn S_i·S_j + J2 Σ_nnn S_i·S_j,   g = J2/J1,
expanded about the plaquette state of Fig. 4(c): four-spin plaquettes, with every second
column of plaquettes shifted by one lattice site. Exchange inside a plaquette, with both
diagonals, is unperturbed. Exchange between plaquettes is multiplied by x. The series are
the energies of the singlet and triplet excitations at the momentum of the minimum gap.
J1 = 1. The paper goes to x^6, and this calculation to x^5.
"""
import json
import glc

# The plaquettes form a triangular lattice, and each one touches six others.
cell = glc.unit_cell([0, 2], [2, 1])
plaquette = [cell.add_site(r) for r in ([-1/2, -1/2], [1/2, -1/2], [1/2, 1/2], [-1/2, 1/2])]

# The paper's k = (0, 2π/√3) is the middle of an edge of the triangular Brillouin zone.
# Neighbouring plaquettes are in phase along (0, 2) and out of phase along (2, 1) and (2, -1).
# The other edge midpoints do not give the printed slope of the triplet gap.
k = [0, 1/2]  # in units of 2π, along the reciprocal vectors of the cell

data = {}
for name, g in [("g25", 0.25), ("g45", 0.45)]:
    model = glc.model(cell, spin=0.5)
    model.add_exchange(glc.neighbours(cell), 1)
    model.add_exchange(glc.neighbours(cell, shell=2), g)

    calc = glc.local_product(model, blocks=[plaquette], order=5, symmetry=True)
    # Levels of one plaquette above its ground state: 1, 2, 3 are the triplet at J1 and
    # 4 is the singlet at 2(J1 - J2).
    calc.add_excitations(levels=[[1, 2, 3, 4]])
    result = calc.run(threads=8)
    data[name] = {{1: "singlet", 3: "triplet"}[branch["multiplicity"]]: branch["energy"]
                  for branch in result.band_branches([k])[0]["branches"]}

with open("result.json", "w") as f:
    json.dump(data, f)
