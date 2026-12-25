"""McKenzie, J. Phys. A 8, L102 (1975), the series below Eq. (1).

Ising model on the face-centred cubic lattice,
    H = -J Σ_<ij> σ_i σ_j,  σ = ±1.
High-temperature series in K = J/kT for the susceptibility.
"""
import json
import glc
import glc.experimental as ex

cell = glc.unit_cell([0, 1, 1], [1, 0, 1], [1, 1, 0])
cell.add_site([0, 0, 0])
model = glc.model(cell, spin=glc.classical_ising())
model.add_exchange(glc.neighbours(cell), -1)

# The order counts two powers of 1/T that belong to the field, so 17 gives
# the susceptibility through K^15, the last term in the paper.
# There are 106,952 graphs, just over the default limit of 100,000.
calc = ex.renormalized_high_temperature(model, order=17, arithmetic="rational",
                                        limits={"max_clusters": 2_000_000})
calc.add_observable("spin", glc.spin("z"))
chi = calc.run(threads=8).susceptibility("spin").coefficients

with open("result.json", "w") as f:
    json.dump({"T chi": [str(c) for c in chi[1:]]}, f)
