"""Obokata, Ono and Oguchi, J. Phys. Soc. Jpn. 23, 516 (1967). Spin-1/2 ferromagnets with
anisotropic exchange on the chain, square and simple cubic lattices.

    H = -(J/2) Σ_<ij> [a σᶻ_i σᶻ_j + b (σˣ_i σˣ_j + σʸ_i σʸ_j)] - m h Σ_i σᶻ_i,  Eq. (1), σ = 2S.
High-temperature series in x = J/kT through x⁷ for the reduced susceptibility χ₀ = kT χ/(N m²).
Σσᶻ commutes with the exchange, so χ₀ is the variance of Σσᶻ per site at h = 0.
"""
import json
import glc

axes = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
data = {}
for d, name in [(1, "Chain"), (2, "Square"), (3, "Cubic")]:
    cell = glc.unit_cell(*axes[:d])
    cell.add_site([0, 0, 0])
    data[name] = []
    # At a = 1 the coefficients are polynomials in b² of degree three at most. Four values fix them.
    for b in [0, 1, 2, 3]:
        model = glc.model(cell, spin=0.5)
        model.add_exchange(glc.neighbours(cell), [[-2*b, 0, 0], [0, -2*b, 0], [0, 0, -2]])
        calc = glc.high_temperature(model, order=7, algorithm="abstract_graphs")
        calc.add_static_structure_factor({"sigma_z": glc.spin([0, 0, 2])})
        data[name].append([b, calc.run().variance("sigma_z").coefficients])

with open("result.json", "w") as f:
    json.dump(data, f)
