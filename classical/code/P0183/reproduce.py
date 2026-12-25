"""Hsiao and Lin, Physica A 252, 211 (1998), Eqs. (4)-(7).

Square-lattice Ising model with equal first- and second-neighbour coupling,
    H = -J Σ_<ij> σ_i σ_j,  σ = ±1.
High-temperature series in J/kT for ln Z per site and the susceptibility.
"""
import json
import glc
import glc.experimental as ex

cell = glc.unit_cell([1, 0], [0, 1])
site = cell.add_site([0, 0])
model = glc.model(cell, spin=glc.classical_ising())
for neighbour in ([1, 0], [0, 1], [1, 1], [1, -1]):
    model.add_exchange(site, site, neighbour, -1)

# Order 19 gives χ through power 17. The number of graphs passes the default limit
# of 100,000 at order 17 and grows about fourfold per order.
calc = ex.renormalized_high_temperature(
    model, order=19, arithmetic="rational",
    limits={"max_clusters": 6_500_000, "max_support_workspace_bytes": 10 * 1024**3})
calc.add_observable("spin", glc.spin("z"))
result = calc.run(threads=3)

data = {"ln Z": [str(c) for c in result.log_partition().coefficients],
        "T chi": [str(c) for c in result.susceptibility("spin").coefficients[1:]]}
with open("result.json", "w") as f:
    json.dump(data, f)
