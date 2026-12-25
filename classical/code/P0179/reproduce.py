"""Yousif and Bowers, J. Phys. A 17, 3389 (1984), Tables 1 and 2. Ising model with spins 1/2 and S.

The two spins alternate on the two sublattices of the square, simple cubic and bcc lattices,
    H = -J Σ_<ij> σ_i s_j - h (Σ_i σ_i + Σ_j s_j),  K = J/kT,
with σ = ±1/2 and s = -S, ..., S. High-temperature series in K for ln Z and the uniform
zero-field susceptibility. The paper covers every S. The spins here are S = 1 and 3/2.
"""
import json
import glc

# Vectors of the two-site cell, the position of the second site, and the order.
# Two powers of 1/T belong to the field, so order 9 gives the susceptibility through K⁷, as
# in the paper. The heat capacity in the paper goes to K¹⁰, which takes too long on bcc.
lattices = {
    "sq":  ([[1, 1], [1, -1]], [1, 0], 10),
    "sc":  ([[0, 1, 1], [1, 0, 1], [1, 1, 0]], [1, 0, 0], 10),
    "bcc": ([[2, 0, 0], [0, 2, 0], [0, 0, 2]], [1, 1, 1], 9),
}
data = {}
for lattice, (vectors, position, order) in lattices.items():
    cell = glc.unit_cell(*vectors)
    a = cell.add_site([0]*len(vectors))
    b = cell.add_site(position)
    for twice_S in (2, 3):
        model = glc.model(cell, spin={a: 1/2, b: twice_S/2})
        model.add_exchange(glc.neighbours(cell), [[0, 0, 0], [0, 0, 0], [0, 0, -1]])
        calc = glc.high_temperature(model, order=order, algorithm="abstract_graphs")
        calc.add_observable("Sz", glc.spin("z"))
        result = calc.run(threads=8)
        data[f"mixed{lattice}{twice_S}"] = {
            "ln Z": result.log_partition().coefficients,
            "T chi": result.susceptibility("Sz").coefficients[1:]}

with open("result.json", "w") as f:
    json.dump(data, f)
