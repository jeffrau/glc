"""McKenzie, J. Phys. A 16, 2875 (1983), Tables 1-3. Ising model on the fcc lattice.

    H = -J Σ_<ij> S_i S_j - mH Σ_i S_i,  K = J/kT.
High-temperature series in K for spin 1/2 (S = ±1) and for spin 1 (S = -1, 0, 1). The paper does
not write H out. This form gives the terms ln cosh(mH/kT) + 6 ln cosh K of its Eq. (2a).
"""
import json
import glc
import glc.experimental as ex

cell = glc.unit_cell([0, 1, 1], [1, 0, 1], [1, 1, 0])
cell.add_site([0, 0, 0])
bonds = glc.neighbours(cell)

# Spin 1/2: ln Z and its second and fourth derivatives with respect to h = mH/kT. The order
# counts the powers of 1/T that belong to the field, so 18 gives the fourth derivative
# through K^14, the last term in the paper.
model = glc.model(cell, spin=glc.classical_ising())
model.add_exchange(bonds, -1)
# Order 18 has more graphs than the default limit of 100,000. The memory limit is divided
# between the threads, so there are only two.
calc = ex.renormalized_high_temperature(
    model, order=18, field_order=4, arithmetic="rational",
    limits={"max_clusters": 4_000_000, "max_support_workspace_bytes": 7 * 1024**3})
calc.add_observable("S", glc.spin("z"))
result = calc.run(threads=2)
data = {
    "ln Z": [str(c) for c in result.log_partition().coefficients],
    "second derivative": [str(c) for c in result.field_derivative("S", 2).coefficients[2:]],
    "fourth derivative": [str(c) for c in result.field_derivative("S", 4).coefficients[4:]],
}

# Spin 1: ln Z through K^12 gives the energy through K^11. Table 3 goes to K^14.
model = glc.model(cell, spin=1)
model.add_exchange(bonds, [[0, 0, 0], [0, 0, 0], [0, 0, -1]])
calc = glc.high_temperature(model, order=12, algorithm="abstract_graphs", arithmetic="rational")
data["ln Z, spin 1"] = [str(c) for c in calc.run(threads=8).log_partition().coefficients]

with open("result.json", "w") as f:
    json.dump(data, f)
