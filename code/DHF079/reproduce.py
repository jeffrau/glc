"""Oosawa, Kato, Tanaka, Kakurai, Müller and Mikeska, Phys. Rev. B 65, 094426 (2002). TlCuCl3.

Spin-1/2 Heisenberg model, Eq. (1), H = Σ_<ij> J_ij S_i·S_j. J couples the two spins of a dimer.
The spins of dimers a lattice vector (lmn) apart are coupled by J_(lmn) if they have the same
position in their dimers, and by J'_(lmn) if not. Triplet energy through sixth order in all
the interdimer couplings about isolated dimers, with the values in Table III.
"""
import json
import glc

J = 5.68  # meV, as are the others
J100, J100p = 0.34, 1.70
J201p = 2.56
J1, J1p = 0.91, -0.57  # J and J' for (1 1/2 1/2)

# One dimer at the corner of the cell and one at (0, 1/2, 1/2). l and r are the left and right
# spin of a dimer in Fig. 1. Only the distances between dimers matter for the energy.
cell = glc.unit_cell([1, 0, 0], [0, 1, 0], [0, 0, 1])
l1, r1 = [cell.add_site([0, 0, 0]) for _ in range(2)]
l2, r2 = [cell.add_site([0, 1/2, 1/2]) for _ in range(2)]

model = glc.model(cell, spin=0.5)
for l, r in [(l1, r1), (l2, r2)]:
    model.add_exchange(l, r, [0, 0, 0], J)
    model.add_exchange(l, l, [1, 0, 0], J100)
    model.add_exchange(r, r, [1, 0, 0], J100)
    # Fig. 1 draws J'_(100) from r to l, like the other J'. The curves in Figs. 5 and 6 only
    # agree if it runs from l to r, as in Table 1 of Mikeska and Müller, Appl. Phys. A 74
    # (Suppl.), S580 (2002), for KCuCl3. This choice is inferred from the curves.
    model.add_exchange(l, r, [1, 0, 0], J100p)
    model.add_exchange(r, l, [2, 0, 1], J201p)

# Neighbours at (1, 1/2, 1/2) and (1, -1/2, 1/2). J' always joins r to l. J joins the right
# spins on one of the two and the left spins on the other. The glide plane, which reverses b,
# exchanges these roles for the second dimer.
for i, j, shift, same in [(r1, l2, [1, 0, 0], (r1, r2)), (r1, l2, [1, -1, 0], (l1, l2)),
                          (r2, l1, [1, 1, 1], (l2, l1)), (r2, l1, [1, 0, 1], (r2, r1))]:
    model.add_exchange(i, j, shift, J1p)
    model.add_exchange(*same, shift, J1)

# The crystal symmetry saves clusters. There are still more than the default limit of 100,000.
calc = glc.local_product(model, blocks=[[l1, r1], [l2, r2]], order=6, symmetry=True,
                         limits={"max_clusters": 2_000_000})
calc.add_excitations()
result = calc.run(threads=8)

# Hopping of a triplet from the first dimer to a dimer at R. States 0-2 are the triplet on the
# first dimer of a cell and 3-5 the triplet on the second. The components are equivalent.
hopping = []
for (i, j, (x, y, z)), series in result.hopping.items():
    if i == 0 and j in (0, 3):
        R = [x, y, z] if j == 0 else [x, y + 1/2, z + 1/2]
        hopping.append([R, [c.real for c in series]])

with open("result.json", "w") as f:
    json.dump(hopping, f)
