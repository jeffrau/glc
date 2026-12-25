"""McKenzie, Domb and Hunter, J. Phys. A 15, 3909 (1982), Eq. (3).
The hyper-fcc series was corrected in J. Phys. A 16, 4427 (1983).

Classical Heisenberg model on three four-dimensional lattices,
    H = -J Σ_<ij> S_i·S_j,  K = J/kT,  |S| = 1.
"""
import json
from itertools import product
import glc
import glc.experimental as ex

# GLC lattices have up to three dimensions, so (x, y, z, w) is placed at (x + 17w, y, z).
# A bond changes x and w by at most one. Two different sites with the same position
# are therefore at least 17 bonds apart, too far to matter at these orders.
#
# Squared bond length, and two more orders than the highest power of K:
lattices = {
    "hfcc_heis": (2, 11),   # 24 neighbours, K^9
    "hbcc_heis": (4, 13),   # 16 neighbours (±1, ±1, ±1, ±1), K^11
    "hsc_heis": (1, 14),    # 8 neighbours, K^12
}
data = {}
for name, (length2, order) in lattices.items():
    cell = glc.unit_cell([1, 0, 0], [0, 1, 0], [0, 0, 1])
    site = cell.add_site([0, 0, 0])
    model = glc.model(cell, spin=glc.classical_heisenberg())
    for x, y, z, w in product((-1, 0, 1), repeat=4):
        # Each bond once: keep one of ±(x, y, z, w).
        if x*x + y*y + z*z + w*w == length2 and (x, y, z, w) > (0, 0, 0, 0):
            model.add_exchange(site, site, [x + 17*w, y, z], -1)

    calc = ex.renormalized_high_temperature(model, order=order, arithmetic="rational")
    calc.add_observable("Sx", glc.spin("x"))
    chi = calc.run(threads=8).susceptibility("Sx").coefficients
    data[name] = [str(c) for c in chi[1:]]  # T χ

with open("result.json", "w") as f:
    json.dump(data, f)
