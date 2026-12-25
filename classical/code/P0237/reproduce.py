"""Campostrini et al., Phys. Rev. B 63, 214503 (2001), Tables XVII and XVIII.

Two models on the simple cubic lattice with a two-component vector φ on each site,
    φ⁴, Eq. (5):          H = -β Σ_<xy> φ_x·φ_y + Σ_x [φ_x² + λ(φ_x² - 1)²],
    dd-XY, Eqs. (6)-(7):  H = -β Σ_<xy> φ_x·φ_y - D Σ_x φ_x², where φ_x is either 0 or a unit vector,
with weight exp(-H). Series in β for the spin correlations summed over the lattice.

GLC's classical spins have unit length, so these weights cannot be entered. However, the local weight
enters each coefficient only through the moments of φ² at β = 0, and the coefficient is a polynomial in
them that is the same for every weight. Here the series are calculated for local weights that GLC does
have. compare.py finds the polynomials from them and puts in the moments of the two weights above.

The spins used are S = (Sˣ, Sʸ, z) on the unit sphere, and φ = (Sˣ, Sʸ) is coupled:
    H' = -Σ_<xy> φ_x·R(q) φ_y - t Σ_x z_x²ᵃ,  weight exp(-βH').
The potential gives φ² = 1 - z² the local weight exp(βt z²ᵃ), so t and a change its moments.
R(q) turns φ by an angle q on bonds along the x axis and is 1 on the others. This is the model in a frame
that turns by q at each step along x, so a uniform field in this frame gives the response at wavevector q.
"""
import json
from fractions import Fraction
import glc
import glc.experimental as ex

cell = glc.unit_cell([1, 0, 0], [0, 1, 0], [0, 0, 1])
site = cell.add_site([0, 0, 0])
z = glc.spin_components()[2]

data = []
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
            data.append({"a": a, "v": v, "t": t, "chi": {
                k: [str(c) for c in result.field_derivative("Sx", k).coefficients[k:]]
                for k in range(2, derivatives + 1, 2)}})

with open("result.json", "w") as f:
    json.dump(data, f)
