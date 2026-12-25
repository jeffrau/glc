"""Pardini, Singh, Katanin and Sushkov, Phys. Rev. B 78, 024439 (2008), Tables I and II.

Spin-1/2 and spin-1 antiferromagnets on the square lattice, Eq. (1),
    H = Σ_r [Jx S_r·S_{r+x} + Jy S_r·S_{r+y}],  Jx = 1.
The SˣSˣ and SʸSʸ parts are multiplied by λ, and the spin stiffness is expanded in λ
about the Néel state.

Turn the axes of the spins about y by an angle θ per lattice spacing along x (or y).
To order θ² each bond along that direction, with exchange J, gains
    θ J (Sˣ_r Sᶻ_{r+1} - Sᶻ_r Sˣ_{r+1}) - (θ²/2) J (Sˣ_r Sˣ_{r+1} + Sᶻ_r Sᶻ_{r+1}),
and the energy per site gains ρ θ²/2, Eqs. (2)-(4). These terms are not scaled by λ.
"""
import json
import glc

cell = glc.unit_cell([1, 1], [1, -1])
a, b = cell.add_site([0, 0]), cell.add_site([1, 0])
# The two bonds per cell in each direction, both pointing along +x or +y.
bonds = {"x": [cell.bond(a, b, [0, 0]), cell.bond(b, a, [1, 1])],
         "y": [cell.bond(a, b, [0, -1]), cell.bond(b, a, [1, 0])]}

data = {}
for spin, order in [(1/2, 8), (1, 7)]:
    for Jy in [0.3, 0.5, 0.7, 0.9]:
        J = {"x": 1, "y": Jy}
        model = glc.model(cell, spin=spin)
        for axis in "xy":
            model.add_exchange(bonds[axis], J[axis])
        for axis in "xy":
            linear = glc.bond_operator(bonds[axis], [[0, 0, J[axis]], [0, 0, 0], [-J[axis], 0, 0]])
            quadratic = glc.bond_operator(bonds[axis], [[-J[axis], 0, 0], [0, 0, 0], [0, 0, -J[axis]]])
            calc = glc.ising(model, axes=[[0, 0, 1], [0, 0, -1]], order=order, algorithm="sites")
            calc.add_static_response(linear, kind="twist", contact=quadratic)
            stiffness = calc.run(threads=8).static_response().stiffness
            data[f"square_{int(2*spin)}_{Jy} rho_s{axis}"] = stiffness.coefficients

with open("result.json", "w") as f:
    json.dump(data, f)
