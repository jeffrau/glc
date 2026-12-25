"""Campostrini, Hasenbusch, Pelissetto and Vicari, arXiv:cond-mat/0701069 (2007).

Two-component vectors φ on the simple cubic lattice with any weight for the length of φ, Eqs. (1) and (2),
    Z = ∫ Π_x dμ(φ_x) exp(-H),  H = -β Σ_<xy> φ_x·φ_y,  dμ(φ) = f(|φ|) dφ⁽¹⁾dφ⁽²⁾.
Series in β for the spin correlations summed over the lattice.

The weight enters each coefficient only through the moments of φ², and the coefficient is a polynomial in
them that is the same for every weight, Eq. (9). The paper gives these polynomials. Here the series are
calculated for several weights, and compare.py finds the polynomials from them.

The spins used are S = (Sˣ, Sʸ, z) on the unit sphere, and φ = (Sˣ, Sʸ) is coupled:
    H' = -Σ_<xy> φ_x·R(q) φ_y - t Σ_x z_x²ᵃ,  weight exp(-βH').
The potential gives φ² = 1 - z² the local weight exp(βt z²ᵃ), so t and a change its moments.
R(q) turns φ by an angle q on bonds along the x axis and is 1 on the others. This is the model in a frame
that turns by q at each step along x, so a uniform field in this frame gives the response at wavevector q.
The XY model, Eq. (3), is calculated directly and to higher order. There |φ| = 1.
"""
import json
from fractions import Fraction
import glc
import glc.experimental as ex

cell = glc.unit_cell([1, 0, 0], [0, 1, 0], [0, 0, 1])
site = cell.add_site([0, 0, 0])
z = glc.spin_components()[2]

data = {"spheres": []}
for a in range(1, 6):
    # The coefficient of βⁿ is a polynomial of degree n in cos q. Six values of q determine it for n ≤ 5.
    for v in range(6):  # v = tan(q/2) keeps cos q and sin q rational
        cos, sin = Fraction(1 - v*v, 1 + v*v), Fraction(2*v, 1 + v*v)
        # At q = 0, the first ten field derivatives through total order 17. The order counts one power of β
        # for each derivative, so 2j derivatives reach β^(17-2j). For q ≠ 0 the second derivative through β⁸.
        order, derivatives = (17, 10) if v == 0 else (10, 2)
        # The coefficient of βᴺ is a polynomial of degree N in t, so N + 1 values of t determine it.
        for t in range(order - 1):
            model = glc.model(cell, spin=glc.classical_heisenberg())
            model.set_onsite(site, -t*z**(2*a))
            model.add_exchange(site, site, [1, 0, 0], [[-cos, sin, 0], [-sin, -cos, 0], [0, 0, 0]])
            for step in ([0, 1, 0], [0, 0, 1]):
                model.add_exchange(site, site, step, [[-1, 0, 0], [0, -1, 0], [0, 0, 0]])
            calc = ex.renormalized_high_temperature(model, order=order, field_order=derivatives,
                                                    arithmetic="rational")
            calc.add_observable("Sx", glc.spin("x"))
            result = calc.run()
            # Divide by the powers of β that belong to the field.
            data["spheres"].append({"a": a, "v": v, "t": t, "chi": {
                k: [str(c) for c in result.field_derivative("Sx", k).coefficients[k:]]
                for k in range(2, derivatives + 1, 2)}})

# XY model. The first ten field derivatives through total order 22, so 2j derivatives reach β^(22-2j).
# The number of clusters is above the default limit of 100,000.
model = glc.model(cell, spin=glc.classical_planar())
model.add_exchange(glc.neighbours(cell), -1)
calc = ex.renormalized_high_temperature(model, order=22, field_order=10, arithmetic="rational",
                                        limits={"max_clusters": 1_000_000})
calc.add_observable("Sx", glc.spin("x"))
result = calc.run(threads=8)
data["xy"] = {"chi": {k: [str(c) for c in result.field_derivative("Sx", k).coefficients[k:]]
                      for k in range(2, 11, 2)}}

# Correlations <Sˣ(0) Sˣ(x)> for every x, through β⁹. This also needs more than the default limit.
calc = glc.high_temperature(model, order=9, symmetry=True, limits={"max_clusters": 7_000_000})
calc.add_static_structure_factor({"Sx": glc.spin("x")})
pairs = calc.run(threads=8).connected_correlations("Sx", "Sx")
data["xy"]["correlations"] = [[r, [c.real for c in series]] for r, series in pairs.items()]

with open("result.json", "w") as f:
    json.dump(data, f)
