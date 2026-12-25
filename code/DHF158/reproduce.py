"""Gómez Albarracín, Arlego and Rosales, Phys. Rev. B 90, 174403 (2014), arXiv:1410.5502.
Spin-1/2 four-leg tube, Eqs. (1)-(3).

    H = J0 Σ S_{n,a}·S_{n,a+1} - h Σ Sᶻ_{n,a} + J1 Σ S_{n,a}·S_{n+1,a} + J2 Σ S_{n,a}·S_{n+1,a+1}
n counts the four-spin plaquettes and a = 1...4 goes round one, with a = 5 the same as a = 1.
Energies of one plaquette in another state on the magnetization plateaux M = 0, 1 and 2, to
second order in J1 and J2 about isolated plaquettes, with J0 = 1.
"""
import json
import glc

cell = glc.unit_cell([1])
ring = [cell.add_site([0]) for _ in range(4)]
pairs = list(zip(ring, ring[1:] + ring[:1]))  # (a, a+1)

# An isolated plaquette is a singlet for h < J0, a triplet up to 2 J0 and a quintet above. Total
# Sᶻ is conserved, so h only shifts the energies. Here the excited state costs J0/4 in each case.
fields = {
    "h1 particle": 0.75,  # a triplet among singlets, w₁ in Eq. (18)
    "h1 hole": 1.25,      # a singlet among triplets, w₄ in Eq. (16)
    "h2 particle": 1.75,  # a quintet among triplets, w₅ in Eq. (18)
    "h2 hole": 2.25,      # a triplet among quintets, w₈ in Eq. (18)
}

data = {}
for name, h in fields.items():
    data[name] = {}
    # Three directions give the terms in J1², J2² and J1 J2.
    for direction, J1, J2 in [("J1", 1, 0), ("J2", 0, 1), ("J1=J2", 1, 1)]:
        model = glc.model(cell, spin=0.5, field=[0, 0, h])
        for a, b in pairs:
            model.add_exchange(a, b, [0], 1)
            model.add_exchange(a, a, [1], J1)
            model.add_exchange(a, b, [1], J2)
        calc = glc.local_product(model, blocks=[ring], order=2)
        calc.add_excitations()
        hopping = calc.run().hopping
        # Amplitudes to move by 0, 1 and 2 plaquettes.
        data[name][direction] = [[c.real for c in hopping.get((0, 0, (r, 0, 0)), [0, 0, 0])]
                                 for r in range(3)]

with open("result.json", "w") as f:
    json.dump(data, f)
