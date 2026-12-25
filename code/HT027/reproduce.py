"""Bernu et al., Phys. Rev. B 87, 155107 (2013), Supplement, Appendix D. Kagome J1-J2-Jd model.

    H = Σ_<ij> J_ij S_i·S_j,  spin 1/2,
with J1 between nearest neighbours, J2 between second neighbours and Jd across the hexagons.
High-temperature series per spin for the uniform susceptibility χ and the specific heat C.

With J1 = 1 the coefficients of βⁿ in χ/β and in C are polynomials of degree n in ν2 = J2/J1 and
ν3 = Jd/J1. Exact values at enough pairs (ν2, ν3) fix them.
"""
import json
from math import sqrt
import glc

cell = glc.unit_cell([1, 0], [1/2, sqrt(3)/2], coordinates="fractional")
sites = [cell.add_site(position) for position in ([0, 0], [1/2, 0], [0, 1/2])]

def series(nu2, nu3, order):
    """C through βᴺ and χ through βᴺ⁻¹, for order N. The field takes two powers of β."""
    model = glc.model(cell, spin=0.5)
    model.add_exchange(glc.neighbours(cell), 1)
    if nu2:
        model.add_exchange(glc.neighbours(cell, shell=2), nu2)
    if nu3:
        # Each spin sits on one diagonal through the centres of the hexagons beside it.
        for site, diagonal in zip(sites, ([-1, 1], [0, -1], [-1, 0])):
            model.add_exchange(site, site, diagonal, nu3)
    # With three exchanges there are more clusters than the default limit of 100,000.
    calc = glc.high_temperature(model, order=order, symmetry=True, arithmetic="rational",
                                limits={"max_clusters": 4_500_000})
    calc.add_observable("Sz", glc.spin("z"))
    result = calc.run(threads=8)
    return {"nu": [nu2, nu3], "C": result.heat_capacity().coefficients,
            "chi": result.susceptibility("Sz").coefficients}

# The four models of the paper, each with fewer exchanges and more orders than the one before.
# The paper goes further in all four. A polynomial of degree N in one variable needs N + 1 points.
# In two variables it needs (N + 1)(N + 2)/2, here a triangle of points.
v = [0, 1, -1, 2, -2, 3, -3, 4, -4, 5, -5]
data = {
    "M12d": [series(v[i], v[k-i], 8) for k in range(9) for i in range(k+1)],
    "M120": [series(nu2, 0, 9) for nu2 in v[:10]],
    "M10d": [series(0, nu3, 10) for nu3 in v],
    "M100": [series(0, 0, 13)],
}

with open("result.json", "w") as f:
    json.dump(data, f, default=str)  # exact fractions as text
