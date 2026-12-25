"""Uhrig and Normand, Phys. Rev. B 58, R14705 (1998). Coupled spin-1/2 chains for (VO)2P2O7, Fig. 1.

Each chain alternates between bonds 1 (dimers) and λ. Between facing dimers of neighbouring
chains, μa couples spins at the same end and μb spins at opposite ends,
    H = Σ [S_1·S_2 + λ S_2·S_1' + μa (S_1·T_1 + S_2·T_2) + μb (S_1·T_2 + S_2·T_1)],
where S_1' belongs to the next dimer of the chain and T to the dimer in the next chain.
The hopping amplitudes of one triplet are expanded about isolated dimers to third order in λ,
μa and μb together, as in Eq. (1). They are polynomials in λ, μ- = μa - μb and μ+ = μa + μb.
"""
import json
import glc

cell = glc.unit_cell([1, 0], [0, 1])  # along the chains and across them
s1, s2 = cell.add_site([0, 0]), cell.add_site([0, 0])

# λ, μa and μb are all multiplied by the expansion parameter, so order n holds the terms of
# total degree n. With λ = 1, four values each of μ- and μ+ separate these terms.
grid = [-1, -0.5, 0.5, 1]
data = []
for minus in grid:
    for plus in grid:
        mu_a, mu_b = (plus + minus)/2, (plus - minus)/2
        model = glc.model(cell, spin=0.5)
        model.add_exchange(s1, s2, [0, 0], 1)
        model.add_exchange(s2, s1, [1, 0], 1)  # λ
        if mu_a:
            model.add_exchange(s1, s1, [0, 1], mu_a)
            model.add_exchange(s2, s2, [0, 1], mu_a)
        if mu_b:
            model.add_exchange(s1, s2, [0, 1], mu_b)
            model.add_exchange(s2, s1, [0, 1], mu_b)
        calc = glc.local_product(model, blocks=[[s1, s2]], order=3)
        calc.add_excitations()
        result = calc.run()
        # The three triplet states are equivalent. Keep the first, for hops by i dimers along
        # the chain and j chains across.
        hopping = {f"{i} {j}": [c.real for c in series]
                   for (a, b, (i, j, _)), series in result.hopping.items() if a == b == 0}
        data.append({"minus": minus, "plus": plus, "hopping": hopping})

with open("result.json", "w") as f:
    json.dump(data, f)
