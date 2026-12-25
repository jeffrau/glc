"""Arlego and Brenig, Phys. Rev. B 78, 224415 (2008), arXiv:0808.2229, Figs. 2 and 4.

Spin-1/2 J1-J2-J3 model on the square lattice, divided into four-spin plaquettes, Eqs. (1)-(3).
The exchange is J0 = 1 on the edges of a plaquette, J1 between nearest neighbours in different
plaquettes, and J2 and J3 between all second and third neighbours, with each bond counted once.
Energy of one triplet excitation of the plaquettes, on lines J2 = bJ1 and J3 = cJ1, in powers of
J1. Everything but the plaquette edges is perturbation, also J2 inside a plaquette, Eq. (4).
"""
import json
import glc

cell = glc.unit_cell([2, 0], [0, 2])
plaquette = [cell.add_site(r) for r in ([0, 0], [0, 1], [1, 1], [1, 0])]

def inside(bond):
    """Does the bond join two spins of one plaquette?"""
    return not any(bond.shift)

data = {}
for b, c, order, internal in [
        (0.15, 0.76, 5, True),  # Fig. 2, dashed
        (0.2, 0.12, 5, True),   # Fig. 2, solid, and Fig. 4
        (0.3, 0.05, 4, True),   # Fig. 4 at fourth order. The paper also has the fifth.
        (0, 0.39, 4, True),     # Fig. 4 at fourth order. The paper also has the fifth.
        # The same without J2 inside the plaquettes, to look for the origin of a disagreement.
        (0.2, 0.12, 4, False),
        (0.3, 0.05, 4, False)]:
    model = glc.model(cell, spin=0.5)
    edges = []
    for bond in glc.neighbours(cell):
        exchange = model.add_exchange(bond, 1)
        if inside(bond):
            edges.append(exchange)
    for bond in glc.neighbours(cell, shell=2):
        if internal or not inside(bond):
            model.add_exchange(bond, b)
    model.add_exchange(glc.neighbours(cell, shell=3), c)

    calc = glc.local_product(model, blocks=[plaquette], strong=edges, order=order, symmetry=True)
    calc.add_excitations()  # the lowest excitation of a plaquette is a triplet
    result = calc.run(threads=8)
    # The three spin components hop alike. Displacements are in plaquettes.
    name = str(b) if internal else f"{b} without internal J2"
    data[name] = [[shift[:2], [z.real for z in amplitude]]
                  for (to, start, shift), amplitude in result.hopping.items() if to == start == 0]

with open("result.json", "w") as f:
    json.dump(data, f)
