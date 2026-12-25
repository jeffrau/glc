"""Betts, Elliott and Lee, Phys. Lett. A 29, 150 (1969). Spin-1/2 XY model on the fcc lattice.

Eq. (1) of the paper, with a†_i = S⁺_i, is
    H = -J Σ_<ij> (a†_i a_j + a†_j a_i) = -2J Σ_<ij> (Sˣ_i Sˣ_j + Sʸ_i Sʸ_j),  J = 1.
High-temperature series in K = J/kT for ln Z and the specific heat per spin through K¹⁰.
The paper goes to K¹¹.
"""
import json
import glc

cell = glc.unit_cell([0, 1, 1], [1, 0, 1], [1, 1, 0])
cell.add_site([0, 0, 0])
model = glc.model(cell, spin=0.5)
model.add_exchange(glc.neighbours(cell), [[-2, 0, 0], [0, -2, 0], [0, 0, 0]])

# There are more than twenty million clusters. The default limit is 100,000.
calc = glc.high_temperature(model, order=10, symmetry=True, arithmetic="rational",
                            limits={"max_clusters": 24_000_000})
result = calc.run(threads=8)

with open("result.json", "w") as f:
    json.dump({"logZ": result.log_partition().coefficients_text,
               "C": result.heat_capacity().coefficients_text}, f)
