"""Oitmaa, Hamer and Zheng, Series Expansion Methods (Cambridge, 2006), Chapter 6.

Transverse-field Ising chain in the disordered phase, Eq. (6.19), in Pauli matrices σ = 2S:
    H = Σ_i (1 - σᶻ_i) - μ Σ_i σˣ_i σˣ_{i+1}.
The unperturbed ground state has all spins up and a particle is a down spin. The energy,
the one- and two-particle effective Hamiltonians and the amplitudes <one particle|S|0>
are expanded to μ⁶ for the infinite chain and for the book's open clusters of two and three sites.
The three-site wave functions, Eqs. (6.21) and (6.22), are calculated as well.
"""
import json
import numpy as np
import glc

data = {}

# Infinite chain and open clusters. The constant 1 per site is left out here.
for name, n in [("chain", 1), ("two sites", 2), ("three sites", 3)]:
    cell = glc.unit_cell([n])
    spins = [cell.add_site([i]) for i in range(n)]
    model = glc.model(cell, spin=0.5, field=[0, 0, 2])
    bonds = [(0, 0, [1])] if name == "chain" else [(i, i+1, [0]) for i in range(n-1)]
    for i, j, shift in bonds:
        model.add_exchange(spins[i], spins[j], shift, [[-4, 0, 0], [0, 0, 0], [0, 0, 0]])
    calc = glc.high_field(model, order=6)
    calc.add_two_particle()
    calc.add_dynamical_structure_factor({"x": glc.spin("x"), "y": glc.spin("y")})
    result = calc.run()
    data[name] = {
        "energy": result.energy_per_cell.coefficients,
        # [particle at m, spin component at i, distance in cells, coefficients as (real, imaginary)]
        "amplitudes": {probe["name"]: [[t["a"], t["b"], t["delta"][0], t["coefficients"]]
                                       for t in probe["transition_amplitudes"]]
                       for probe in result["dynamics"]["probes"]},
        "hopping": [[m, i, r[0], [c.real for c in series]]
                    for (m, i, r), series in result.hopping.items()],
        # [initial pair and its separation in cells, final pair and separation, shift, coefficients]
        "pairs": [[i, j, u[0], m, n, v[0], r[0], [c.real for c in series]]
                  for ((i, j, u), (m, n, v), r), series in result.two_particle.interaction.items()]}

# Wave functions of the three-site cluster. The cluster is one GLC site with eight states.
states = ["+++", "-++", "+-+", "++-", "--+", "-+-", "+--", "---"]
H0 = np.diag([2*s.count("-") for s in states])
V = np.zeros((8, 8))
flipped = {"+": "-", "-": "+"}
for s in states:
    V[states.index(flipped[s[0]] + flipped[s[1]] + s[2]), states.index(s)] = -1
    V[states.index(s[0] + flipped[s[1]] + flipped[s[2]]), states.index(s)] = -1

# X_s = |s><+++| + |+++><s| gives <ψ₀|X_s|ψ₀> = 2 ψ₀(s) ψ₀(+++) and, for one particle,
# <ψ₁(m)|X_s|ψ₀> = ψ₁(m; s) ψ₀(+++).
X = {}
for s in states:
    X[s] = np.zeros((8, 8))
    X[s][states.index(s), 0] += 1
    X[s][0, states.index(s)] += 1
model = glc.model()
cluster = model.add_local(H0.tolist(), {s: X[s].tolist() for s in states}, v=V.tolist())
data["ground state"] = {}
for s in ("+++", "--+", "-+-"):  # +-- has the same amplitude as --+
    calc = glc.local_product(model, order=6)
    calc.add_observable(s, glc.operator(cluster, s))
    data["ground state"][s] = calc.run().expectation(s, per="cell").coefficients
calc = glc.local_product(model, order=6)
calc.add_dynamical_structure_factor({s: glc.operator(cluster, s) for s in ("-++", "+-+", "++-", "---")})
result = calc.run()
data["one particle"] = {probe["name"]: [[t["a"], [c[0] for c in t["coefficients"]]]
                                        for t in probe["transition_amplitudes"]]
                        for probe in result["dynamics"]["probes"]}

with open("result.json", "w") as f:
    json.dump(data, f)
