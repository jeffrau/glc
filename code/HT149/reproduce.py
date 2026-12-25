"""Kawasaki and Tahir-Kheli, phys. stat. sol. (b) 85, 707 (1978). Paramagnet with diluted bonds.

    H = -Σ_{i,j} [p⁰_ij I₀ Sᶻ_i Sᶻ_j + p⁺_ij I₊ (Sˣ_i Sˣ_j + Sʸ_i Sʸ_j)],  Eqs. (1) and (9).
The sum runs over i and j separately, so each nearest-neighbour bond counts twice. p⁰ and p⁺
are 1 on an intact bond and 0 on a broken one, at random. In the first model p⁰ = p⁺, and in
the second they are independent. Here both have mean 1/2, S = 1/2 and I₊ = 1.
Second and fourth frequency moments of Sˣ and Sᶻ per site at infinite temperature, for
different values of α = I₀/I₊ on a chain.

Dilution is part of the local space here. A site has a spin 1/2 and the labels p⁺ and p⁰ of the
bond to its right, which makes eight states. All are equally likely at infinite temperature and H
does not change the labels, so the trace is the average over random dilution.
"""
import json
import numpy as np
import glc

spin_half = {"x": [[0, 1/2], [1/2, 0]], "y": [[0, -1j/2], [1j/2, 0]], "z": [[1/2, 0], [0, -1/2]]}
one = np.eye(2)
intact = np.diag([0, 1])
operators = {}  # tensor products in the order p⁰, p⁺, spin
for axis, S in spin_half.items():
    operators[axis] = np.kron(np.kron(one, one), S).tolist()
    operators["p+ " + axis] = np.kron(np.kron(one, intact), S).tolist()
    operators["p0 " + axis] = np.kron(np.kron(intact, one), S).tolist()

data = {}
for dilution in ["shared", "independent"]:
    for alpha in [0, 0.5, 1, 2, -1]:
        model = glc.model()
        site = model.add_local(np.zeros((8, 8)).tolist(), operators)
        label = "p+ z" if dilution == "shared" else "p0 z"
        model.add_product(site, "p+ x", site, "x", [1], -2)
        model.add_product(site, "p+ y", site, "y", [1], -2)
        model.add_product(site, label, site, "z", [1], -2*alpha)

        calc = glc.frequency_moments(model, order=4)
        for axis in "xz":
            calc.add_observable(axis, glc.operator(site, axis))
        result = calc.run()
        for i in range(3):  # ka = 0, π/2 and π
            for axis in "xz":
                M = result.frequency_moments(axis, momentum=[i/4], per="cell").real
                data[f"{dilution},{alpha},{i},{axis}"] = {"2": M[2], "4": M[4]}

with open("result.json", "w") as f:
    json.dump(data, f)
