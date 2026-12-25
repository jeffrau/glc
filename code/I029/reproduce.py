"""Hamer, Zheng and Oitmaa, Phys. Rev. B 50, 6877 (1994), Tables I and II.

Spin-1/2 and spin-1 antiferromagnet on the square lattice, expanded in x about the Néel
state. The spin stiffness ρs is the second derivative of the energy per site with respect
to a twist of the spins about y by an angle θ per lattice spacing along y, Eqs. (2.2)-(2.7),
    H = Σ_<lm> [Sᶻ_l Sᶻ_m + x (Sˣ_l Sˣ_m + Sʸ_l Sʸ_m)]
        + θ Σ_i (Sˣ_i Sᶻ_{i+y} - Sᶻ_i Sˣ_{i+y}) - (θ²/2) Σ_i (Sˣ_i Sˣ_{i+y} + Sᶻ_i Sᶻ_{i+y}).
The last two terms do not carry a factor x. Λ = ρs/χ⊥, Eq. (3.7), with the susceptibility
χ⊥ for a uniform field perpendicular to z.

Turning every spin of one sublattice by π about y changes the sign of Sˣ and Sᶻ there. The
Néel state becomes a ferromagnet with one site per cell. On every bond the products of Sˣ and
Sᶻ change sign and SʸSʸ does not. A uniform field along y stays uniform.
"""
import json
import glc

cell = glc.unit_cell([1, 0], [0, 1])
site = cell.add_site([0, 0])
along_y = [cell.bond(site, site, [0, 1])]
linear = glc.bond_operator(along_y, [[0, 0, -1], [0, 0, 0], [1, 0, 0]])
quadratic = glc.bond_operator(along_y, [[1, 0, 0], [0, 0, 0], [0, 0, 1]])  # multiplies θ²/2

data = {}
for spin, order in [(0.5, 10), (1, 6)]:  # The paper goes to 10 for both.
    model = glc.model(cell, spin=spin)
    model.add_exchange(glc.neighbours(cell), [[-1, 0, 0], [0, 1, 0], [0, 0, -1]])

    def expansion():
        # Order 10 needs more than the default limit of 100,000 clusters.
        return glc.ising(model, axes=[[0, 0, 1]], order=order, algorithm="sites", symmetry=True,
                         limits={"max_clusters": 5_000_000})

    calc = expansion()
    calc.add_static_response(linear, kind="twist", contact=quadratic)
    rho = calc.run(threads=8).static_response().stiffness

    calc = expansion()
    calc.add_static_response(glc.spin("y"))
    chi = calc.run(threads=8).static_response().susceptibility

    data[spin] = {"rho": rho.coefficients, "Lambda": (rho/chi).coefficients}

with open("result.json", "w") as f:
    json.dump(data, f)
