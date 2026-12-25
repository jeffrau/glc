"""Krupnitska, Phys. Rev. B 102, 064403 (2020). Octahedral spin-1/2 chain of Fig. 1(b), Eq. (1.1),

    H = Σ_(ij) J_ij s_i·s_j - h Σ_i sᶻ_i.
Cell m has a square of sites (m,1) to (m,4) with exchange J2, and a site (m,5) that connects it
to the next square by J1, J3, J4 and J5. Energy of a magnon on one square of the polarized
state, to second order in the four connecting couplings together, at J2 = 1 and h = 4.
"""
import json
import glc

cell = glc.unit_cell([1])
square = [cell.add_site([0]) for _ in range(4)]
s5 = cell.add_site([0])

couplings = {  # J1, J3, J4, J5
    "0": [0.25, 0.25, 0.25, 0.25],      # ideal geometry, where the magnon cannot move
    "1": [0.2, 0.3, 0.2, 0.3],          # Fig. 3, J1 = J4 = 0.8 and J3 = J5 = 1.2 at J2 = 4
    "2": [0.375, 0.125, 0.375, 0.125],  # a stronger distortion
}

data = {}
for name, (J1, J3, J4, J5) in couplings.items():
    model = glc.model(cell, spin=0.5, field=[0, 0, 4])
    sides = [model.add_exchange(square[i-1], square[i], [0], 1) for i in range(4)]
    # Bonds from (m,1)...(m,4) to (m,5), and from (m,5) to (m+1,1)...(m+1,4). Figure 1(b) draws the
    # couplings with a period of two cells, which is the same chain when J1 = J4 and J3 = J5.
    for site, right, left in zip(square, [J5, J1, J3, J4], [J3, J4, J5, J1]):
        model.add_exchange(site, s5, [0], right)
        model.add_exchange(s5, site, [1], left)
    calc = glc.local_product(model, blocks=[[*square, s5]], strong=sides, order=2)
    # The lowest excitation is one flipped spin on a square with alternating signs, Eq. (2.14).
    calc.add_excitations()
    hopping = calc.run().hopping
    # Amplitudes to stay on a square and to move to the next one.
    data[name] = {"stay": [c.real for c in hopping[0, 0, (0, 0, 0)]],
                  "move": [c.real for c in hopping.get((0, 0, (1, 0, 0)), [0, 0, 0])]}

with open("result.json", "w") as f:
    json.dump(data, f)
