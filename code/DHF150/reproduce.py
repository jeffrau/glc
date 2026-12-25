"""Blosser, Bhartiya, Voneshen and Zheludev, Phys. Rev. B 100, 144406 (2019).

Spin-1/2 ladder with anisotropic exchange, Eqs. (1), (3), (6) and (7). In units of J⊥,
    H = Σ_R S_{R,1}·S_{R,2} + λ H',
    H' = Σ_R Σ_{α=1,2} [S_{R,α}·S_{R+1,α} + A Sᶻ_{R,α} Sᶻ_{R+1,α}
                        + B (-1)^α e_z·(S_{R,α} × S_{R+1,α})] + C Σ_R Sᶻ_{R,1} Sᶻ_{R,2}.
R counts the rungs and α the legs. Energies of the triplet excitations to third order in λ
about isolated rungs.
"""
import json
import glc

cell = glc.unit_cell([1])
leg1, leg2 = cell.add_site([0]), cell.add_site([0.5])

# Through order λ³ the energies are polynomials of at most third degree in A, B and C, and even in
# B because exchanging the legs changes its sign. The paper treats C separately from A and B. Nine
# points then fix the coefficients of 1, A, A², A³, B², AB², C, C² and C³.
points = [(0, 0, 0), (1, 0, 0), (-1, 0, 0), (2, 0, 0), (0, 1, 0), (1, 1, 0),
          (0, 0, 1), (0, 0, -1), (0, 0, 2)]
data = []
for A, B, C in points:
    # Total Sᶻ is conserved. The field only shifts the energies by -0.125 Sᶻ, so that the
    # triplet states appear in the order Sᶻ = 1, 0, -1.
    model = glc.model(cell, spin=0.5, field=[0, 0, 0.125])
    rung = model.add_exchange(leg1, leg2, [0], [[1, 0, 0], [0, 1, 0], [0, 0, 1+C]])
    for leg, D in [(leg1, -B), (leg2, B)]:
        model.add_exchange(leg, leg, [1], [[1, D, 0], [-D, 1, 0], [0, 0, 1+A]])

    # The unperturbed rung exchange is 1. The term with C belongs to λ H'.
    calc = glc.local_product(model, blocks=[[leg1, leg2]], reference_exchanges={rung: 1}, order=3)
    calc.add_excitations(levels="all")
    hopping = calc.run().hopping
    # Amplitude to hop by d rungs.
    amplitudes = {}
    for state, Sz in [(0, "Sz=1"), (1, "Sz=0")]:
        series = [hopping.get((state, state, (d, 0, 0)), [0]*4) for d in range(4)]
        amplitudes[Sz] = [[c.real for c in t] for t in series]
    data.append({"A": A, "B": B, "C": C, "hopping": amplitudes})

with open("result.json", "w") as f:
    json.dump(data, f)
