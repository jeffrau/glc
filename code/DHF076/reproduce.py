"""Kotov, Oitmaa and Zheng, Phys. Rev. B 59, 11377 (1999). Spin-1/2 ladder with staggered
dimerization, Eq. (1),

    H = J⊥ Σ_i S_{1,i}·S_{2,i} + J Σ_i Σ_{α=1,2} [1 + δ (-1)^{i+α}] S_{α,i}·S_{α,i+1},
where i counts the rungs and α the legs. Triplet energy through third order in J/J⊥ about
isolated rungs, with J⊥ = 1, for δ = 0 and δ = 1/2.
"""
import json
import glc

# Two rungs per cell, at i = 0 and i = 1, each with a spin on leg 1 and one on leg 2.
cell = glc.unit_cell([1])
a1, a2, b1, b2 = [cell.add_site([x]) for x in (0, 0, 0.5, 0.5)]

data = {}
for delta in [0, 0.5]:
    model = glc.model(cell, spin=0.5)
    model.add_exchange(a1, a2, [0], 1)
    model.add_exchange(b1, b2, [0], 1)
    model.add_exchange(a1, b1, [0], 1 - delta)
    model.add_exchange(a2, b2, [0], 1 + delta)
    model.add_exchange(b1, a1, [1], 1 + delta)
    model.add_exchange(b2, a2, [1], 1 - delta)

    # The rungs are the unperturbed blocks. The leg exchange is multiplied by J/J⊥.
    calc = glc.local_product(model, blocks=[[a1, a2], [b1, b2]], order=3)
    calc.add_excitations()
    result = calc.run()

    # Hopping of a triplet from rung 0 over r rungs. States 0-2 are the triplet on the first
    # rung of a cell and 3-5 the triplet on the second. The three components are equivalent.
    data[str(delta)] = [[2*shift[0] + j//3, [c.real for c in series]]
                        for (i, j, shift), series in result.hopping.items() if i == 0 and j in (0, 3)]

with open("result.json", "w") as f:
    json.dump(data, f)
