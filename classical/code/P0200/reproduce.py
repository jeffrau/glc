"""Ritchie and Essam, J. Phys. C 10, 3819 (1977), Appendix. Pair correlations of the fcc Ising model.

    H = -J Σ_<ij> σ_i σ_j,  σ = ±1,  K = J/kT.
High-temperature series through K⁵ for <σ_0 σ_r> in zero field, for every r.
"""
import json
import glc

cell = glc.unit_cell([0, 1, 1], [1, 0, 1], [1, 1, 0])
cell.add_site([0, 0, 0])
model = glc.model(cell, spin=1/2)
# σ = 2Sᶻ, so that σ_i σ_j = 4 Sᶻ_i Sᶻ_j.
model.add_exchange(glc.neighbours(cell), [[0, 0, 0], [0, 0, 0], [0, 0, -4]])

calc = glc.high_temperature(model, order=5, algorithm="abstract_graphs", arithmetic="rational")
calc.add_static_structure_factor({"σ": glc.spin([0, 0, 2])})
pairs = calc.run().connected_correlations("σ", "σ")

# r = (n1, n2, n3) in units of a/√2, with a the nearest-neighbour distance.
data = [[[j+k, i+k, i+j], [str(c) for c in series]] for (i, j, k), series in pairs.items()]
with open("result.json", "w") as f:
    json.dump(data, f)
