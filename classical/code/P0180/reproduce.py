"""Ghosh and Shrock, Phys. Rev. B 30, 19 (1984), Eqs. (11)-(19). Diagonal pairs in the Ising model.

Square lattice with equal coupling along both axes,
    H = -J Σ_<ij> σ_i σ_j,  σ = ±1,  K = J/kT.
High-temperature series in K for <σ_00 σ_nn>. The paper writes +J in Eq. (4). The sign does
not matter here, because an even number of bonds joins the two spins.
"""
import json
import glc

cell = glc.unit_cell([1, 0], [0, 1])
cell.add_site([0, 0])
model = glc.model(cell, spin=1/2)
# σ = 2Sᶻ, so that σ_i σ_j = 4 Sᶻ_i Sᶻ_j.
model.add_exchange(glc.neighbours(cell), [[0, 0, 0], [0, 0, 0], [0, 0, -4]])

# The paper's variable is tanh²K, so K¹⁴ gives its first seven powers.
calc = glc.high_temperature(model, order=14, algorithm="abstract_graphs", arithmetic="rational")
calc.add_static_structure_factor({"σ": glc.spin([0, 0, 2])})
pairs = calc.run(threads=8).connected_correlations("σ", "σ")

# Pairs up to n = 6. The leading term is K²ⁿ.
data = {f"d{n}": [str(c) for c in pairs[n, n, 0]] for n in range(1, 7)}
with open("result.json", "w") as f:
    json.dump(data, f)
