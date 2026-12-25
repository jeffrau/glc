"""Baker, Phys. Rev. B 15, 1552 (1977), Eqs. (2.12) and (2.14).

Ising model on the hypercubic lattice in d = 2, 3 and 4 dimensions, Eq. (1.3),
    Z = Σ exp(K Σ_<ij> σ_i σ_j + H Σ_i σ_i),  σ = ±1.
High-temperature series in K for χ = ∂²(ln Z)/∂H² and ∂²χ/∂H² per site at H = 0.
"""
import json
import glc
import glc.experimental as ex

# One bond per site along each of the d axes. GLC lattices have up to three dimensions, so
# (x, y, z, w) is placed at (x + 29w, y, z). A bond changes x or w by one. Two different
# sites with the same position are at least 30 bonds apart, too far to matter at this order.
axes = [[1, 0, 0], [0, 1, 0], [0, 0, 1], [29, 0, 0]]

data = {}
for d in (2, 3, 4):
    cell = glc.unit_cell([1, 0, 0], [0, 1, 0], [0, 0, 1])
    site = cell.add_site([0, 0, 0])
    model = glc.model(cell, spin=glc.classical_ising())
    for axis in axes[:d]:
        model.add_exchange(site, site, axis, -1)

    # The paper stops at K⁹. The order counts the powers of K and H together.
    calc = ex.renormalized_high_temperature(model, order=13, field_order=4, arithmetic="rational")
    calc.add_observable("σ", glc.spin("z"))
    result = calc.run()
    # Leave out the powers of 1/T that belong to the field.
    data[d] = {"chi": [str(c) for c in result.field_derivative("σ", 2).coefficients[2:12]],
               "d2chi/dH2": [str(c) for c in result.field_derivative("σ", 4).coefficients[4:14]]}

with open("result.json", "w") as f:
    json.dump(data, f)
