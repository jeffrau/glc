"""Arlego and Brenig, Phys. Rev. B 84, 134426 (2011). Frustrated four-spin tube, Eqs. (1)-(4),

    H = Σ_n Σ_i [S_{i,n}·S_{i+1,n} + j1 S_{i,n}·S_{i,n+1} + j2 S_{i,n}·S_{i+1,n+1}],
where i = 1...4 runs around ring n and i = 5 is i = 1. All spins are 1/2.
Expansion in j1 and j2 about isolated rings: ground-state energy through order 7, energy of one
triplet at momentum π for j2 = 0 through order 6, and interaction of triplets on neighbouring rings
through order 3.
"""
import json
import glc

def tube(j1, j2, order):
    cell = glc.unit_cell([1])
    ring = [cell.add_site([0]) for _ in range(4)]
    model = glc.model(cell, spin=0.5)
    for a, b in zip(ring, ring[1:] + ring[:1]):
        model.add_exchange(a, b, [0], 1)
        model.add_exchange(a, a, [1], j1)
        if j2:
            model.add_exchange(a, b, [1], j2)
    # The rings are the unperturbed blocks. The rest is multiplied by λ.
    return glc.local_product(model, blocks=[ring], order=order)

# With couplings λ j1 and λ j2, order λⁿ holds all n+1 terms j1ⁿ⁻ᵐ j2ᵐ. Runs at n+1 ratios
# j2/j1 separate them, which takes 8 for the energy at order 7 and 4 for the pairs at order 3.
data = {"energy": [], "pairs": []}
for ratio in [-1, -7/8, -1/2, -1/4, 1/4, 1/2, 7/8, 1]:
    result = tube(1, ratio, order=7).run()
    data["energy"].append([ratio, result.energy.coefficients])

calc = tube(1, 0, order=6)
calc.add_excitations()
triplet, = calc.run(threads=8).branches([1/2])
data["gap"] = triplet.energy.coefficients

def real(series):
    return [c.real for c in series]

for ratio in [-1, -1/2, 1/2, 1]:
    calc = tube(1, ratio, order=3)
    calc.add_two_particle()
    result = calc.run(threads=8)
    # Sᶻ of the three triplet states of a ring.
    m = [result["local_frames"][0]["magnetic_number"][flavor["local_level"]]
         for flavor in result["excitation_flavors"]]
    # Hopping of one triplet over x rings, the same for its three states.
    hopping = [[shift[0], real(series)]
               for (a, b, shift), series in result.hopping.items() if a == b == 0]
    # Interaction of triplets on rings r and r+1 that leaves both states as they are and moves the
    # pair to r+n and r+n+1, as [total Sᶻ, n, series].
    interaction = [[m[before[0]] + m[before[1]], shift[0], real(series)]
                   for (after, before, shift), series in result.two_particle.interaction.items()
                   if after == before and before[2][0] == 1]
    data["pairs"].append([ratio, hopping, interaction])

with open("result.json", "w") as f:
    json.dump(data, f)
