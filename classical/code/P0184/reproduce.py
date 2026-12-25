"""Orrick, Nickel, Guttmann and Perk, J. Stat. Phys. 102, 795 (2001). Square-lattice Ising model.

    H = -J Σ_<ij> σ_i σ_j,  σ = ±1,  K = βJ.
High-temperature series in K for the zero-field susceptibility. The paper refers to the
authors' web page for the coefficients, which go to order 323. This calculation goes to 22.
"""
import json
import glc
import glc.experimental as ex

cell = glc.unit_cell([1, 0], [0, 1])
cell.add_site([0, 0])
model = glc.model(cell, spin=glc.classical_ising())
model.add_exchange(glc.neighbours(cell), -1)

# The order counts two powers of β that belong to the field, so 24 gives K^22. It has more
# graphs than the default limit of 100,000.
calc = ex.renormalized_high_temperature(model, order=24, arithmetic="rational",
                                        limits={"max_clusters": 6_500_000})
calc.add_observable("spin", glc.spin("z"))
chi = calc.run(threads=8).susceptibility("spin").coefficients

with open("result.json", "w") as f:
    json.dump({"T chi": [str(c) for c in chi[1:]]}, f)
