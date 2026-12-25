"""Gelfand, Zheng, Singh, Oitmaa and Hamer, cond-mat/9603025 (Phys. Rev. Lett. 77, 2794).

Spin-1/2 Heisenberg model for CaV4O9, Eq. (1),
    H = J1 Σ S_i·S_j + J1' Σ S_i·S_k + J2 Σ S_i·S_l + J2' Σ S_i·S_m,
with J1 on the sides and J2 on the diagonals of four-spin plaquettes. J1' joins nearest
neighbours and J2' second neighbours on different plaquettes. The paper sets J1 = 1,
J1' = λ, J2 = γ and J2' = λγ and expands the triplet energy in λ about isolated plaquettes.
"""
import json
import glc

# The plaquettes form a square lattice of unit spacing. The paper measures momenta between
# plaquette centres, so all four spins get the same position. a, b, c, d go round a plaquette.
cell = glc.unit_cell([1, 0], [0, 1])
a, b, c, d = [cell.add_site([0, 0]) for _ in range(4)]
x, y = [1, 0], [0, 1]

# A grid of five momenta per direction resolves the harmonics cos(nq) with n ≤ 2.
momenta = [[i/5, j/5] for i in range(5) for j in range(5)]

data = {"momenta": momenta}
for gamma in [0, 0.4, 0.5]:
    model = glc.model(cell, spin=0.5)
    # Sides and diagonals of the plaquette (J1 and J2).
    for i, j in [(a, b), (b, c), (c, d), (d, a)]:
        model.add_exchange(i, j, [0, 0], 1)
    # Links to the next plaquette along x and y (J1').
    model.add_exchange(c, a, x, 1)
    model.add_exchange(d, b, y, 1)
    if gamma:
        for i, j in [(a, c), (b, d)]:
            model.add_exchange(i, j, [0, 0], gamma)
        # Two second-neighbour bonds accompany each link (J2').
        for i, j, shift in [(b, a, x), (c, d, x), (c, b, y), (d, a, y)]:
            model.add_exchange(i, j, shift, gamma)

    calc = glc.local_product(model, blocks=[[a, b, c, d]], order=2)
    calc.add_excitations()
    bands = calc.run().band_branches(momenta)
    # At γ = 1/2 an excited singlet of the plaquette has the same energy as the triplet.
    # The triplet is the branch with three states.
    data[f"cavo_{gamma}"] = [branch["energy"] for band in bands
                             for branch in band["branches"] if branch["multiplicity"] == 3]

with open("result.json", "w") as f:
    json.dump(data, f)
