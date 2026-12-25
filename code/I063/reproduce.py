"""Singh and Gelfand, Phys. Rev. Lett. 61, 2133 (1988). Errata 62, 116 and 63, 1442 (1989).

Spin-1 chain with alternating bonds, anisotropy and biquadratic exchange, Eqs. (1)-(3),
    H = Σ_i ε(i) [(S_i, S_i+1)_Δ - β (S_i, S_i+1)_Δ²],   ε = 1 for even i and λ for odd i,
    (A, B)_Δ = Aᶻ Bᶻ + Δ (Aˣ Bˣ + Aʸ Bʸ).
1. λ = 1 and β = 0. Staggered moment and its structure factor through Δ¹⁸ about the Ising limit.
2. Structure factor μ0 and second moment μ2, Eqs. (4) and (5), and staggered susceptibility χᶻᶻ
   through λ⁵ about isolated dimers. Δ = 1 with β = 0, 1 and 50, and the XY chain, Δ = ∞.
The paper gives no coefficients, only critical points and exponents.
"""
import json
import numpy as np
import glc

data = {}

# 1. Rotating every second spin by π about y turns the Néel state into a ferromagnet with one
#    site per cell. Sˣ and Sᶻ change sign there, so the staggered moment becomes uniform.
cell = glc.unit_cell([1])
cell.add_site([0])
model = glc.model(cell, spin=1)
model.add_exchange(glc.neighbours(cell), [[-1, 0, 0], [0, 1, 0], [0, 0, -1]])
calc = glc.ising(model, axes=[[0, 0, 1]], order=18, algorithm="sites", symmetry=True)
calc.add_observable("M", glc.spin("z"))
calc.add_static_structure_factor({"Sz": glc.spin("z")})
result = calc.run()
data["A"] = {"moment": result.expectation("M").coefficients,
             "structure": result.variance("Sz", momentum=[0]).coefficients}

# 2. A dimer is one site with nine states. L and R are its left and right spins.
raising = np.diag([2**0.5, 2**0.5], 1)
S = {"x": (raising + raising.T)/2, "y": (raising - raising.T)/2j, "z": np.diag([1, 0, -1])}
left = lambda A: np.kron(A, np.eye(3))
right = lambda A: np.kron(np.eye(3), A)

def dimers(components, beta):
    """The chain with the exchange (A, B) = Σ_a A^a B^a over the given components."""
    exchange = sum(left(S[a]) @ right(S[a]) for a in components)
    # The square of the exchange on a weak bond is Σ_ab (R^a R^b)(L^a L^b).
    operators = {"staggered": left(S["z"]) - right(S["z"])}
    for a in components:
        operators |= {"L" + a: left(S[a]), "R" + a: right(S[a])}
        for b in components:
            operators |= {"L" + a + b: left(S[a] @ S[b]), "R" + a + b: right(S[a] @ S[b])}
    model = glc.model()
    dimer = model.add_local(exchange - beta*exchange @ exchange, operators)
    weak = model.cell.bond(dimer, dimer, [1])
    for a in components:
        model.add_product(weak, "R" + a, "L" + a)
        if beta:
            for b in components:
                model.add_product(weak, "R" + a + b, "L" + a + b, -beta)
    return model, dimer

for point, components, beta in [("M", "xyz", 0), ("R", "xyz", 1), ("B50", "xyz", 50),
                                ("C", "xy", 0)]:  # at Δ = ∞, in units of Δ
    model, dimer = dimers(components, beta)
    a = components[0]  # all the components in (A, B) are equivalent
    calc = glc.local_product(model, order=5)
    calc.add_static_structure_factor({side: glc.operator(dimer, side + a) for side in "LR"})
    result = calc.run()

    mu0, mu2 = np.zeros(6), np.zeros(6)
    position = {"L": 0, "R": 1}
    for i in "LR":
        for j in "LR":
            for (cells, _, _), series in result.connected_correlations(i, j).items():
                r = 2*cells + position[j] - position[i]
                # Per spin, summed over the components.
                term = len(components)/2 * (-1)**r * np.real(series)
                mu0 += term
                mu2 += r**2 * term
    data[point] = {"mu0": mu0.tolist(), "mu2": mu2.tolist()}

    if point != "C":
        calc = glc.local_product(model, order=5)
        calc.add_static_response(glc.operator(dimer, "staggered"))
        data[point]["chi"] = calc.run().static_response(per="cell").susceptibility.coefficients

with open("result.json", "w") as f:
    json.dump(data, f)
