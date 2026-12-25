"""Glässner, Bhanot, Creutz and Schilling, Nucl. Phys. B Proc. Suppl. 42, 758 (1995), Table 2.

Ising model on the simple cubic lattice,
    E = -Σ_<ij> s_i s_j,  s = ±1.
High-temperature series in β for ln Z per site, through β²². The paper goes to order 24.
"""
import json
import glc
import glc.experimental as ex

cell = glc.unit_cell([1, 0, 0], [0, 1, 0], [0, 0, 1])
cell.add_site([0, 0, 0])
model = glc.model(cell, spin=glc.classical_ising())
model.add_exchange(glc.neighbours(cell), -1)

# Order 22 has more graphs than the default limit of 100,000.
calc = ex.renormalized_high_temperature(model, order=22, arithmetic="rational",
                                        limits={"max_clusters": 2_000_000})
ln_Z = calc.run(threads=8).log_partition().coefficients

with open("result.json", "w") as f:
    json.dump({"ln Z": [str(c) for c in ln_Z]}, f)
