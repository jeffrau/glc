"""Guttmann and Enting, J. Phys. A 26, 807 (1993), Table 2, last column.

Ising model on the simple cubic lattice. A parallel pair of neighbours has energy -J
and an antiparallel pair +J,
    H = -J Σ_<ij> σ_i σ_j,  σ = ±1.
High-temperature series in K = J/kT for ln Z per site.
"""
import json
import glc
import glc.experimental as ex

cell = glc.unit_cell([1, 0, 0], [0, 1, 0], [0, 0, 1])
cell.add_site([0, 0, 0])
model = glc.model(cell, spin=glc.classical_ising())
model.add_exchange(glc.neighbours(cell), -1)

# There are over 100,000 graphs. max_clusters adds a count limit to the workspace budget.
calc = ex.renormalized_high_temperature(model, order=22, arithmetic="rational",
                                        limits={"max_clusters": 2_000_000})
log_Z = calc.run(threads=8).log_partition().coefficients

with open("result.json", "w") as f:
    json.dump({"log Z": [str(c) for c in log_Z]}, f)
