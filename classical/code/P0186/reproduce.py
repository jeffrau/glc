"""Butera, Comi and Guttmann, Phys. Rev. B 67, 054402 (2003). Spin-S Ising model, square lattice.

Eq. (1) sums over ordered pairs with J/2, as the energy in Eq. (3) shows. Counting each bond once,
    H = -J Σ_<ij> s_i s_j,  s = Sᶻ/S,  Sᶻ = -S, ..., S.
High-temperature series in K = J/kT for the nearest-neighbour correlation, the susceptibility
and second moment of Eqs. (5) and (6), and the fourth field derivative of Eq. (8).
The coefficients are in the report hep-lat/0204007 by Butera and Comi, Secs. III-VI. Three spins
are compared here, S = 1/2, 1 and 3/2.
"""
import json
import glc
import glc.experimental as ex

cell = glc.unit_cell([1, 0], [0, 1])
cell.add_site([0, 0])
bonds = glc.neighbours(cell)

# S = 1/2, with s = ±1. The order counts one power of 1/T for each field derivative, so 24
# gives χ through K²² and 18 gives χ₄ through K¹⁴. The paper goes to K²⁵ and K²³.
ising = glc.model(cell, spin=glc.classical_ising())
ising.add_exchange(bonds, -1)

# Order 24 needs more than the default limit of 100,000 graphs.
calc = ex.renormalized_high_temperature(ising, order=24, arithmetic="rational",
                                        limits={"max_clusters": 6_500_000})
calc.add_observable("s", glc.spin("z"))
second = calc.run(threads=8)

calc = ex.renormalized_high_temperature(ising, order=18, field_order=4, arithmetic="rational")
calc.add_observable("s", glc.spin("z"))
fourth = calc.run(threads=8)

data = {
    "sq1": {
        "ln Z": [str(c) for c in second.log_partition().coefficients],
        "T chi": [str(c) for c in second.susceptibility("s").coefficients[1:]],
        "T^3 chi4": [str(c) for c in fourth.field_derivative("s", 4).coefficients[4:]],
    },
    "sq2": {},
    "sq3": {},
}

# Below, the exchange is -Sᶻ_i Sᶻ_j. compare.py converts from Sᶻ to s = Sᶻ/S.
def model(S):
    m = glc.model(cell, spin=S)
    m.add_exchange(bonds, [[0, 0, 0], [0, 0, 0], [0, 0, -1]])
    return m

# χ₄ through K⁶ for S = 1 and K⁴ for S = 3/2.
for name, S, order in [("sq2", 1, 10), ("sq3", 3/2, 8)]:
    calc = glc.high_temperature(model(S), order=order, field_order=4,
                                arithmetic="rational", algorithm="abstract_graphs")
    calc.add_observable("Sz", glc.spin("z"))
    chi4 = calc.run(threads=8).field_derivative("Sz", 4).coefficients[4:]
    data[name]["T^3 chi4"] = [str(c) for c in chi4]

# Correlations <Sᶻ_0 Sᶻ_r> for every r.
for name, S, order in [("sq1", 1/2, 14), ("sq2", 1, 10), ("sq3", 3/2, 10)]:
    calc = glc.high_temperature(model(S), order=order, algorithm="abstract_graphs",
                                arithmetic="rational")
    calc.add_static_structure_factor({"Sz": glc.spin("z")})
    pairs = calc.run(threads=8).connected_correlations("Sz", "Sz")
    data[name]["correlations"] = [[r, [str(c) for c in series]] for r, series in pairs.items()]

with open("result.json", "w") as f:
    json.dump(data, f)
