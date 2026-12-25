"""Oitmaa, Phys. Rev. B 103, 214446 (2021). Frustrated bilayer of spins 1/2, Eq. (1),

    H = J Σ S_i·S_j + J⊥ Σ S_i·S_k + J× Σ S_i·S_l,   J = 1.
J joins neighbours in each square layer, J⊥ joins the two sites above each other, and J×
joins a site to the neighbours of the site above or below it. Ground-state energy of the two
ordered phases, at one point of Fig. 2(a) each. Both have Néel order in the layers. Spins
joined by J⊥ are antiparallel in AF1 and parallel in AF2.

Expansion about the ordered product state through λ¹⁰, Eqs. (5) to (7): the exchange along
the ordered direction is unperturbed, and the transverse exchange is multiplied by λ.
"""
import json
import glc

def exchange(J, sign):
    """J S_i·S_j for two spins that are ordered parallel (sign = 1) or antiparallel (sign = -1).
    The down spins are rotated by π about x, as in the paper, so that every spin points up."""
    return [[J, 0, 0], [0, sign*J, 0], [0, 0, sign*J]]

cell = glc.unit_cell([1, 0, 0], [0, 1, 0], [0, 0, 3], dimension=2)
layer1, layer2 = cell.add_site([0, 0, 0]), cell.add_site([0, 0, 1])
Jx = 0.2  # J×

data = {}
for phase, Jperp, sign in [("AF1", 1.2, -1), ("AF2", 0.4, 1)]:
    model = glc.model(cell, spin=0.5)
    model.add_exchange(layer1, layer2, [0, 0], exchange(Jperp, sign))
    for direction in [[1, 0], [0, 1]]:
        for i in (layer1, layer2):
            for j in (layer1, layer2):
                # The layers have Néel order, so J× joins parallel spins where J⊥ joins
                # antiparallel ones, and the other way round.
                bond = exchange(1, -1) if i == j else exchange(Jx, -sign)
                model.add_exchange(i, j, direction, bond)
    # Order 10, as in the paper. It has 3.3 million clusters that symmetry does not relate, and
    # the default limit is 100,000.
    calc = glc.ising(model, axes=[[0, 0, 1]]*2, order=10, symmetry=True,
                     limits={"max_clusters": 4_000_000})
    data[phase] = calc.run(threads=8).energy.coefficients  # per spin

with open("result.json", "w") as f:
    json.dump(data, f)
