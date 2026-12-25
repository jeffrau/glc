"""Boukraa et al., J. Phys. A 41, 455202 (2008), Sec. 2.1. Square-lattice Ising model.

    H = -J Σ_<ij> σ_i σ_j,  σ = ±1,  K = J/kT
High-temperature series in K for the susceptibility χ, Eq. (2).
"""
import json
import glc
import glc.experimental as ex

cell = glc.unit_cell([1, 0], [0, 1])
cell.add_site([0, 0])
model = glc.model(cell, spin=glc.classical_ising())
model.add_exchange(glc.neighbours(cell), -1)

# The order counts two powers of K that belong to the field, so 24 gives the susceptibility
# through K²². The authors list 2000 terms. Order 24 needs more than the default limit of
# 100,000 graphs.
calc = ex.renormalized_high_temperature(model, order=24, arithmetic="rational",
                                        limits={"max_clusters": 6_500_000})
calc.add_observable("σ", glc.spin("z"))
chi = calc.run(threads=8).susceptibility("σ").coefficients

with open("result.json", "w") as f:
    json.dump({"T chi": [str(c) for c in chi[1:]]}, f)
