"""Nayak, Blosser, Zheludev and Mila, Phys. Rev. Lett. 124, 087203 (2020). Frustrated ladder.

    H = J⊥ Σ_i S_{i,1}·S_{i,2} + J∥ Σ_{i,j} S_{i,j}·S_{i+1,j}
        + J× Σ_i (S_{i,1}·S_{i+1,2} + S_{i,2}·S_{i+1,1}) - h Σ Sᶻ_{i,j}
i counts the rungs and j = 1, 2 the legs, with spin 1/2. For J× = J∥ the triplets on the rungs
do not move, and neighbouring ones form bound pairs. The paper expands in δJ = J∥ - J× and drops
terms of order (δJ)²/J⊥. This is first order in J∥ and J× about isolated rungs. Energies of one
triplet and of the bound pairs at that order, with J⊥ = J∥ = 1 and h = 0.
"""
import json
import glc

cell = glc.unit_cell([1])
leg1, leg2 = cell.add_site([0]), cell.add_site([0])
momenta = [[0], [0.25], [0.5]]  # k = 0, π/2 and π
spins = {1: "S", 3: "T", 5: "Q"}  # total spin 0, 1 and 2 of a pair, by number of states

data = {"dJ": [0, 1/8, 1/4], "one": [], "S": [], "T": [], "Q": []}
for dJ in data["dJ"]:
    model = glc.model(cell, spin=0.5)
    model.add_exchange(leg1, leg2, [0], 1)
    for a, b in [(leg1, leg2), (leg2, leg1)]:
        model.add_exchange(a, a, [1], 1)
        model.add_exchange(a, b, [1], 1 - dJ)
    calc = glc.local_product(model, blocks=[[leg1, leg2]], order=1)
    calc.add_two_particle()
    result = calc.run()

    # Keep the first-order terms. A triplet costs J⊥ and a pair 2 J⊥ at order zero.
    data["one"].append([k["branches"][0]["energy"][1] for k in result.band_branches(momenta)])
    pairs = [{spins[pole.multiplicity]: pole.energy.coefficients[1] for pole in k.poles}
             for k in result.pair_bound_series(momenta)]
    for s in spins.values():
        data[s].append([k[s] for k in pairs])

with open("result.json", "w") as f:
    json.dump(data, f)
