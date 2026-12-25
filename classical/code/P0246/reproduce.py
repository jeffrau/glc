"""Ho-Ting-Hun and Oitmaa, J. Phys. A 8, 1920 (1975), Eqs. (1)–(8).

Ising ferromagnet on the tetrahedron (pyrochlore) lattice,
    H = -J Σ_<ij> σ_i σ_j,  σ = ±1.
This gives the zero-field susceptibility per spin, Σ_r <σ_0 σ_r>, through (J/kT)¹².
The paper goes to order 16.
"""
import json
import glc

# Four sites per cell, each with six neighbours.
cell = glc.unit_cell([0, 2, 2], [2, 0, 2], [2, 2, 0])
for position in ([0, 0, 0], [0, 1, 1], [1, 0, 1], [1, 1, 0]):
    cell.add_site(position)

# σ = 2Sᶻ for quantum spins 1/2, so that J σσ' = 4J SᶻS'ᶻ.
model = glc.model(cell, spin=1/2)
model.add_exchange(glc.neighbours(cell), [[0, 0, 0], [0, 0, 0], [0, 0, -4]])

# An equal-time correlation, unlike a field derivative, uses no powers of 1/kT for the field.
calc = glc.high_temperature(model, order=12, algorithm="abstract_graphs", arithmetic="rational")
calc.add_static_structure_factor({"sigma": glc.spin("z", weights=[2, 2, 2, 2])})
chi = calc.run(threads=8).variance("sigma").coefficients

with open("result.json", "w") as f:
    json.dump([str(c) for c in chi], f)
