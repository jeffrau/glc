"""Bhattacharyya, De, Gazit and Auerbach, Phys. Rev. B 109, 035117 (2024), Eq. (7), Appendix A.

Hard-core bosons on the square lattice, with S⁺ creating a boson. Without a magnetic field,
    H = -t Σ_<ij> (S⁺_i S⁻_j + h.c.) - μ Σ_i Sᶻ_i.
High-temperature series for log Z per site, through β⁸. The magnetization and the conductivity
sum rule are derivatives of log Z with respect to μ and t.
"""
import json
import glc

cell = glc.unit_cell([1, 0], [0, 1])
cell.add_site([0, 0])

# The coefficient of βⁿ is a sum of terms t²ᵏ μⁿ⁻²ᵏ with 2k ≤ n. The lattice is bipartite, so
# there are no odd powers of t. Five values of t at μ = 1 separate the terms through β⁸.
mu = 1
data = {}
for t in range(5):
    model = glc.model(cell, spin=0.5, field=[0, 0, mu])
    # S⁺_i S⁻_j + h.c. = 2 (Sˣ_i Sˣ_j + Sʸ_i Sʸ_j)
    model.add_exchange(glc.neighbours(cell), [[-2*t, 0, 0], [0, -2*t, 0], [0, 0, 0]])
    calc = glc.high_temperature(model, order=8, arithmetic="rational", symmetry=True)
    data[t] = calc.run(threads=8).log_partition().coefficients_text

with open("result.json", "w") as f:
    json.dump(data, f)
