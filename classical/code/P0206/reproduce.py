"""McKenzie, J. Phys. A 13, 1007 (1980). Ising model on two four-dimensional lattices.
The series are printed in the companion paper, McKenzie and Gaunt, J. Phys. A 13, 1015 (1980).

    H = -J Σ_<ij> s_i s_j - mH Σ_i s_i,  s = ±1.
High-temperature series in K = J/kT for the fourth field derivative of ln Z at zero field.
"""
import json
from itertools import product
import glc
import glc.experimental as ex

# GLC lattices have up to three dimensions, so (x, y, z, w) is placed at (x + 29w, y, z).
# A bond changes x and w by at most one. Two different sites with the same position
# are therefore at least 29 bonds apart, too far to matter at these orders.
#
# Squared bond length and highest power of K:
lattices = {
    "hfcc": (2, 9),   # hyper-face-centred cubic, 24 neighbours such as (1, 1, 0, 0)
    "hbcc": (4, 11),  # hyper-body-centred cubic, 16 neighbours (±1, ±1, ±1, ±1)
}
data = {}
for name, (length2, order) in lattices.items():
    cell = glc.unit_cell([1, 0, 0], [0, 1, 0], [0, 0, 1])
    site = cell.add_site([0, 0, 0])
    model = glc.model(cell, spin=glc.classical_ising())
    for x, y, z, w in product((-1, 0, 1), repeat=4):
        # Each bond once: keep one of ±(x, y, z, w).
        if x*x + y*y + z*z + w*w == length2 and (x, y, z, w) > (0, 0, 0, 0):
            model.add_exchange(site, site, [x + 29*w, y, z], -1)

    # The order also counts the four powers of 1/T that belong to the field.
    calc = ex.renormalized_high_temperature(model, order=order+4, field_order=4,
                                            arithmetic="rational")
    calc.add_observable("s", glc.spin("z"))
    fourth = calc.run().field_derivative("s", 4).coefficients
    data[name] = [str(c) for c in fourth[4:]]

with open("result.json", "w") as f:
    json.dump(data, f)
