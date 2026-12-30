"""Rogiers, Phys. Lett. A 58, 295 (1976). Anisotropic Heisenberg model on the fcc lattice.

Spin 1/2, nearest neighbours, Eq. (1),
    H = -J Σ_<ij> (S⁻_i S⁺_j + S⁺_i S⁻_j + 2η Sᶻ_i Sᶻ_j) = -2J Σ_<ij> (Sˣ_i Sˣ_j + Sʸ_i Sʸ_j + η Sᶻ_i Sᶻ_j).
High-temperature series in K = βJ for ln Z per spin through K⁶ and for the fluctuation of the
transverse spin through K⁵, with J = 1.
"""
import json
import glc

cell = glc.unit_cell([0, 1, 1], [1, 0, 1], [1, 1, 0])
cell.add_site([0, 0, 0])

# The coefficients are polynomials in η of degree six at most. Seven values fix them.
# Loop over 2η, because exact arithmetic needs integer couplings.
data = []
for two_eta in [-3, -2, -1, 0, 1, 2, 3]:
    model = glc.model(cell, spin=0.5)
    model.add_exchange(glc.neighbours(cell), [[-2, 0, 0], [0, -2, 0], [0, 0, -two_eta]])

    calc = glc.high_temperature(model, order=6, arithmetic="rational", symmetry=True)
    log_Z = calc.run().log_partition()

    # Variance of Σ_i 2Sˣ_i per spin. There are over 100,000 clusters. max_clusters adds a count limit to
    # the workspace budget.
    calc = glc.high_temperature(model, order=5, symmetry=True, limits={"max_clusters": 1_500_000})
    calc.add_static_structure_factor({"2Sx": glc.spin([2, 0, 0])})
    Y = calc.run(threads=8).variance("2Sx")

    data.append({"eta": two_eta/2, "ln Z": log_Z.coefficients_text, "Y": Y.coefficients})

with open("result.json", "w") as f:
    json.dump(data, f)
