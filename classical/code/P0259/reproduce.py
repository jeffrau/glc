"""Campostrini, Pelissetto, Rossi and Vicari, Phys. Rev. E 65, 066127 (2002), Eq. (12).

Ordinary Ising model on the simple cubic lattice,
    H = -Σ_<ij> s_i s_j,  s = ±1.
High-temperature series in β = 1/T for the fourth derivative of log Z in a field.
"""
import json
import glc
import glc.experimental as ex

cell = glc.unit_cell([1, 0, 0], [0, 1, 0], [0, 0, 1])
cell.add_site([0, 0, 0])
model = glc.model(cell, spin=glc.classical_ising())
model.add_exchange(glc.neighbours(cell), -1)

# The order counts four powers of β that belong to the field, so 24 gives β²⁰. The paper goes to 21.
# There are three million blocks, more than the default limit, and the run may use 8 GB of memory.
calc = ex.renormalized_high_temperature(model, order=24, field_order=4, arithmetic="rational",
                                        limits={"max_clusters": 4_000_000,
                                                "max_support_workspace_bytes": 8 << 30})
calc.add_observable("s", glc.spin("z"))
chi4 = calc.run(threads=8).field_derivative("s", 4).coefficients[4:]

with open("result.json", "w") as f:
    json.dump({"chi4": [str(c) for c in chi4]}, f)
