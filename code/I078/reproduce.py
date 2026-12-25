"""Jimbo, Kedem, Konno, Miwa and Weston, hep-th/9502060. XYZ chain with a free end.

The perturbation theory of Section 4.2 (p. 17) uses the semi-infinite chain
    H = Σ_{k≥1} [ (σᶻ_{k+1} σᶻ_k + 1)/2 - 2ε (σ⁺_{k+1} σ⁻_k + σ⁻_{k+1} σ⁺_k)
                                        - 2εΓ (σ⁺_{k+1} σ⁺_k + σ⁻_{k+1} σ⁻_k) ].
It is expanded in ε about the Néel state with the first spin down. The result is the
magnetization <σᶻ_1> of the end spin, through order ε⁴.
"""
import json
import glc

# Four linked flips starting at the end change the energy of the first five bonds at most,
# so 12 spins stand for the infinite chain.
length = 12

data = {}
for Gamma in [0, 1]:
    model = glc.model()
    spins = [model.add_spin(0.5, [k]) for k in range(length)]
    for a, b in zip(spins, spins[1:]):
        # The flips are -ε [(1 + Γ) σˣσˣ + (1 - Γ) σʸσʸ], and σ = 2S.
        model.add_exchange(a, b, [0], [[-4*(1 + Gamma), 0, 0], [0, -4*(1 - Gamma), 0], [0, 0, 2]])

    neel = [[0, 0, -1 if k % 2 == 0 else 1] for k in range(length)]
    calc = glc.ising(model, axes=neel, order=4)
    calc.add_observable("end", glc.spin([0, 0, 2], site=spins[0]))
    # The value for the whole chain, not divided by its 12 spins.
    data[f"Gamma={Gamma}"] = calc.run().expectation("end", per="cell").coefficients

with open("result.json", "w") as f:
    json.dump(data, f)
