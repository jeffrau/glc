"""Ferer, Phys. Rev. B 4, 3964 (1971), Table I. Classical Heisenberg ferromagnet in a field.

Unit vectors on the fcc lattice, Eq. (1.1),
    H = -J Σ_<ij> S_i·S_j - mH Σ_i Sᶻ_i,  v = J/kT,  h = mH/kT.
High-temperature series for the connected correlation Γ(r) = <Sᶻ_0 Sᶻ_r> - <Sᶻ_0><Sᶻ_r>.
"""
import json
import glc

cell = glc.unit_cell([0, 1, 1], [1, 0, 1], [1, 1, 0])
cell.add_site([0, 0, 0])

data = {}
# With J = 1 and mH fixed, the coefficient of 1/Tᵏ sums the terms vⁿ hʲ with n + j = k and is
# an even polynomial in mH. Five fields separate the terms in h² (see compare.py).
for mH in [0, 2, 4, 5, 6]:
    model = glc.model(cell, spin=glc.classical_heisenberg(), field=[0, 0, mH])
    model.add_exchange(glc.neighbours(cell), -1)
    # Order 7 gives Γ through v⁷ at h = 0. Order 6 gives the h² term through v⁴. The paper goes to v¹⁰ and
    # v⁸. There are over 100,000 clusters. max_clusters adds a count limit to the workspace budget.
    calc = glc.high_temperature(model, order=6 if mH else 7, symmetry=True,
                                limits={"max_clusters": 3_000_000})
    calc.add_static_structure_factor({"Sz": glc.spin("z")})
    pairs = calc.run(threads=8).connected_correlations("Sz", "Sz")
    # r = (x, y, z) in units of a/√2, with a the nearest-neighbour distance.
    data[mH] = [[j+k, i+k, i+j, [c.real for c in series]] for (i, j, k), series in pairs.items()]

with open("result.json", "w") as f:
    json.dump(data, f)
