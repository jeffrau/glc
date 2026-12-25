"""Uhrig and Schulz, Phys. Rev. B 54, R9624 (1996), cond-mat/9606001.

Dimerized spin-1/2 chain, Eq. (1),
    H = J Σ_i [(1 + (-1)^i δ) S_i·S_{i+1} + α S_i·S_{i+2}].
The paper sets J(1+δ) = 1 and expands about isolated dimers in λ = (1-δ)/(1+δ), the weak bond, at
fixed ᾱ = α/(1-δ), as corrected in the erratum, Phys. Rev. B 58, 2900 (1998). The second-neighbour
bond is then αJ = ᾱλ.
Energy ω(k) of one triplet, and the weight p0(k) of its peak in the resolvent of Sᶻ(k), through
first order in λ.
"""
import json
import glc

# Neighbouring spins are one unit apart, as in the paper. The strong bond joins a and b.
cell = glc.unit_cell([2])
a, b = cell.add_site([0]), cell.add_site([1])

# Eight wave vectors k resolve the harmonics cos(nk) with n ≤ 3. GLC takes q = k/π.
momenta = [[i/4] for i in range(8)]

data = {"k/pi": [q for q, in momenta]}
for alpha in [0, 1]:  # At first order in λ everything is linear in ᾱ, so two values are enough.
    model = glc.model(cell, spin=0.5)
    model.add_exchange(a, b, [0], 1)
    model.add_exchange(b, a, [1], 1)
    if alpha:
        model.add_exchange(a, a, [1], alpha)
        model.add_exchange(b, b, [1], alpha)

    # Exchange inside a block is the unperturbed part. The rest is multiplied by λ.
    calc = glc.local_product(model, blocks=[[a, b]], order=1)
    calc.add_excitations(momenta=momenta)
    calc.add_dynamical_structure_factor({"Sz": glc.spin("z")})
    result = calc.run()

    # The three triplet states are degenerate, so each momentum has one branch.
    data[f"alpha={alpha}"] = {
        "energy": [result.branches(q)[0].energy.coefficients for q in momenta],
        "weight": [result.one_particle_weight("Sz", momentum=q).coefficients for q in momenta]}

with open("result.json", "w") as f:
    json.dump(data, f)
