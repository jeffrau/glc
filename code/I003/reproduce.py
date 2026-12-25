"""Oitmaa and Hamer, Phys. Rev. B 77, 224435 (2008). Spin-1 antiferromagnet on the square lattice.

    H = J Σ_<ij> S_i·S_j - D Σ_i (Sᶻ_i)²,  J = 1.
Expansions in λ about the Néel state. λ multiplies every term that is not diagonal in the spin
component along the order.
    D ≥ 0  Order along z, Eqs. (3) and (4). Energy and staggered moment to order 12, magnon
           energies to order 11 (Figs. 2 to 5).
    D < 0  Order in the plane. The paper then names the ordering axis z and the hard axis x,
           Eqs. (8) to (10). Magnon energies to order 10 (Fig. 10).

Rotating every spin of one sublattice by π about y turns the Néel state into a ferromagnet with one
site per cell: Sˣ and Sᶻ change sign there and Sʸ does not. The staggered moment becomes uniform.
A magnon at momentum k is created by Sʸ at k, so for D < 0 the Goldstone mode is at (π, π), as in
the paper.
"""
import json
import glc

cell = glc.unit_cell([1, 0], [0, 1])
site = cell.add_site([0, 0])
Sx, _, Sz = glc.spin_components()

def expansion(anisotropy, order):
    model = glc.model(cell, spin=1)
    model.set_onsite(site, anisotropy)
    model.add_exchange(glc.neighbours(cell), [[-1, 0, 0], [0, 1, 0], [0, 0, -1]])
    return glc.ising(model, axes=[[0, 0, 1]], order=order, algorithm="sites", symmetry=True)

# Momenta in units of 2π, ten steps for each side of the paths in Figs. 4 and 10.
def path(*corners):
    points = [corners[0]]
    for (x, y), (u, v) in zip(corners, corners[1:]):
        points += [[x + (u - x)*k/10, y + (v - y)*k/10] for k in range(1, 11)]
    return points

data = {"easy axis": {}, "easy plane": {}}

for D in (0, 0.1, 0.2, 0.5, 1, 2, 5):
    calc = expansion(-D*Sz**2, order=12)
    calc.add_observable("moment", glc.spin("z"))
    result = calc.run(threads=8)
    data["easy axis"][D] = {"energy": result.energy.coefficients,
                            "moment": result.expectation("moment").coefficients}
    if D > 0:
        # Fig. 5 has the gap at k = 0 for each D, and Fig. 4 the band at D = 1.
        calc = expansion(-D*Sz**2, order=11)
        calc.add_excitations()
        result = calc.run(threads=8)
        momenta = path([0, 0], [1/2, 0], [1/4, 1/4], [0, 0]) if D == 1 else [[0, 0]]
        data["easy axis"][D]["magnon"] = [result.band_series(k).coefficients for k in momenta]

for D in (-1, -5):
    calc = expansion(-D*Sx**2, order=10)
    calc.add_excitations()
    result = calc.run(threads=8)
    momenta = path([0, 0], [1/2, 0], [1/2, 1/2], [0, 0])
    data["easy plane"][D] = [result.band_series(k).coefficients for k in momenta]

with open("result.json", "w") as f:
    json.dump(data, f)
