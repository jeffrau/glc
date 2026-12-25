"""Guttmann and Enting, J. Phys. A 27, 8007 (1994), the new coefficient a_24.

Ising model on the simple cubic lattice,
    H = -J Σ_<ij> σ_i σ_j,  σ = ±1.
High-temperature series in K = J/kT for ln Z per site, through K^24.
The paper also gives a_26.
"""
import json
import glc
import glc.experimental as ex

cell = glc.unit_cell([1, 0, 0], [0, 1, 0], [0, 0, 1])
cell.add_site([0, 0, 0])
model = glc.model(cell, spin=glc.classical_ising())
model.add_exchange(glc.neighbours(cell), -1)

# There are 3,087,483 graphs, more than the default limit of 100,000.
calc = ex.renormalized_high_temperature(model, order=24, arithmetic="rational",
                                        limits={"max_clusters": 4_000_000})
ln_Z = calc.run(threads=8).log_partition().coefficients

with open("result.json", "w") as f:
    json.dump({"ln Z": [str(c) for c in ln_Z]}, f)
