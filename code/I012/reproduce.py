"""Applegate, Oitmaa and Singh, Phys. Rev. B 81, 024505 (2010), Tables I and II.

Spin-1/2 and spin-1 antiferromagnets on the square lattice, Eq. (1),
    H = Σ_i [J1a S_i·S_{i+x} + J1b S_i·S_{i+y}] + J2 Σ_<<ij>> S_i·S_j,  J1a = 1,
where J2 couples both diagonals. The ground state has stripes: antiferromagnetic
along x and ferromagnetic along y, with ordering momentum (π, 0).
Every coupling keeps its SᶻSᶻ part and has the rest multiplied by λ. Magnon energy
and its curvature at k = 0 through λ⁸, for the spin-wave velocities along x and y.

Rotating the spins in every second column by π about y turns the stripes into a
ferromagnet with one site per cell: Sˣ and Sᶻ change sign there and Sʸ does not.
"""
import json
from math import pi
import glc

cell = glc.unit_cell([1, 0], [0, 1])
site = cell.add_site([0, 0])

def rotated(J):
    """Exchange J between a rotated and an unrotated column."""
    return [[-J, 0, 0], [0, J, 0], [0, 0, -J]]

data = {}
for spin in [0.5, 1]:
    for J1b, J2 in [(-0.2, 0.4), (0.0, 0.4), (0.2, 0.4), (0.2, 0.9), (0.8, 1.4)]:
        model = glc.model(cell, spin=spin)
        model.add_exchange(site, site, [1, 0], rotated(1))
        if J1b:
            model.add_exchange(site, site, [0, 1], J1b)
        model.add_exchange(site, site, [1, 1], rotated(J2))
        model.add_exchange(site, site, [1, -1], rotated(J2))
        # More clusters than the default limit of 100,000.
        calc = glc.ising(model, axes=[[0, 0, 1]], order=8, algorithm="sites",
                         symmetry=True, limits={"max_clusters": 2_000_000})
        calc.add_excitations()
        result = calc.run(threads=8)
        for axis, direction in [("x", [1/(2*pi), 0]), ("y", [0, 1/(2*pi)])]:  # k in radians
            branch, = result.branches([0, 0], direction=direction)
            data[f"{spin}_{J1b}_{J2} {axis}"] = {"energy": branch.energy.coefficients,
                                                 "curvature": branch.curvature.coefficients}

with open("result.json", "w") as f:
    json.dump(data, f)
