"""Guttmann and Enting, hep-lat/9312083 (1994), Eq. (1), Tables 2 and 3 and Appendix 1.

Potts model with q states on the simple cubic lattice. Two neighbours in different states cost
an energy ΔE. Up to the constant ΔE per bond this is
    H = -ΔE Σ_<ij> δ(s_i, s_j),  s = 0, ..., q-1.
High-temperature series for ln Z per site in K = ΔE/kT, for q = 2 through order 14, and for q = 3, 4
and 5 through order 4.
"""
import json
import glc
import glc.experimental as ex

cell = glc.unit_cell([1, 0, 0], [0, 1, 0], [0, 0, 1])
site = cell.add_site([0, 0, 0])
data = {}

# For q = 2 the states are Ising spins, δ = (1 + σ_i σ_j)/2. This series is for H = -Σ σ_i σ_j,
# in powers of K/2. The paper also goes to order 14.
model = glc.model(cell, spin=glc.classical_ising())
model.add_exchange(glc.neighbours(cell), -1)
calc = ex.renormalized_high_temperature(model, order=14, arithmetic="rational")
data["Ising"] = [str(c) for c in calc.run().log_partition().coefficients]

# For larger q, δ is a sum of products of projectors, one for each state. The paper goes to
# order 21 for q = 3 and to order 14 for q = 4 and 5.
for q in (3, 4, 5):
    P = {f"p{s}": [[int(i == j == s) for j in range(q)] for i in range(q)] for s in range(q)}
    spin = glc.local_space([[0]*q]*q, P, physical_spins=1)
    model = glc.model(cell, sites={site: spin})
    for name in P:
        model.add_product(glc.neighbours(cell), name, name, -1)
    calc = glc.high_temperature(model, order=4, symmetry=True)
    data[q] = calc.run(threads=8).log_partition().coefficients

with open("result.json", "w") as f:
    json.dump(data, f)
