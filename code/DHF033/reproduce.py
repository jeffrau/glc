"""Zheng, Kotov and Oitmaa, Phys. Rev. B 57, 11439 (1998). Frustrated two-leg spin-1/2 ladder,

    H = Σ_i [J∥ (S_{1,i}·S_{1,i+1} + S_{2,i}·S_{2,i+1}) + J⊥ S_{1,i}·S_{2,i}
             + J2 (S_{1,i}·S_{2,i+1} + S_{2,i}·S_{1,i+1})],
with J2 on the diagonals, Eq. (1). Expansion about isolated rungs in 1/y1 = J∥/J⊥ at fixed
y2 = J2/J∥, Eqs. (10) and (11), for the ground-state energy and the triplet gap. J⊥ = 1.
"""
import json
import glc

data = {}
for name, y2 in [("rung_y0_5", 0), ("rung_y1_5", 0.2), ("rung_y2_5", 0.4),
                 ("rung_y3_5", 0.6), ("rung_y4_5", 0.8)]:
    cell = glc.unit_cell([1])
    leg1, leg2 = cell.add_site([0]), cell.add_site([0.5])
    model = glc.model(cell, spin=0.5)
    model.add_exchange(leg1, leg2, [0], 1)
    model.add_exchange(leg1, leg1, [1], 1)
    model.add_exchange(leg2, leg2, [1], 1)
    if y2:
        model.add_exchange(leg1, leg2, [1], y2)
        model.add_exchange(leg2, leg1, [1], y2)

    # The table has the energy through order 23 and the gap through order 13.
    energy = glc.local_product(model, blocks=[[leg1, leg2]], order=23).run().energy
    calc = glc.local_product(model, blocks=[[leg1, leg2]], order=13)
    calc.add_excitations(momenta=[])
    result = calc.run()

    # Hopping of one of the three equivalent triplets by r rungs.
    hopping = [[shift[0], [c.real for c in series]]
               for (i, j, shift), series in result.hopping.items() if i == j == 0]
    data[name] = {"energy": energy.coefficients, "hopping": hopping}

with open("result.json", "w") as f:
    json.dump(data, f)
