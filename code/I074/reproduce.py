"""Carlson, Kivelson, Nussinov and Emery, Phys. Rev. B 57, 14704 (1998).

Spin-1/2 antiferromagnet on the d-dimensional hypercubic lattice,
    H = (1/d) Σ_<ij> [Sᶻ_i Sᶻ_j + y (Sˣ_i Sˣ_j + Sʸ_i Sʸ_j)],  y = J⊥/Jz, Jz = 1,
expanded in y about the Néel state. Three calculations, each giving the energy per spin:
  1. the square and cubic lattices, with the staggered moment, Eqs. (7) and (8)
  2. ladders, infinite in one direction and two sites wide in the others, Eq. (85)
  3. the square lattice with static holes (t = V = 0), Eqs. (24), (43), (44), (64), (66)
"""
import json
from fractions import Fraction
from itertools import product
import glc

def neel(sites):
    """Classical spin direction on each site, up or down by sublattice."""
    return [[0, 0, (-1)**sum(r)] for r in sites]

data = {}

# 1. Square and cubic lattices, with two sites in the magnetic cell.
for d, vectors in [(2, [[1, 1], [1, -1]]),
                   (3, [[0, 1, 1], [1, 0, 1], [1, 1, 0]])]:
    cell = glc.unit_cell(*vectors)
    sites = [[0]*d, [1] + [0]*(d-1)]
    for r in sites:
        cell.add_site(r)
    model = glc.model(cell, spin=0.5)
    model.add_exchange(glc.neighbours(cell), Fraction(1, d))
    calc = glc.ising(model, axes=neel(sites), order=4, algorithm="sites", arithmetic="rational")
    calc.add_observable("m", glc.spin("z", weights=[1, -1]))
    result = calc.run()
    data[f"{d}D"] = {"E": result.energy.coefficients_text,
                     "m": result.expectation("m").coefficients_text}

# 2. Ladders with 2^(d-1) legs. The magnetic cell has two sites along each leg.
for d in [2, 3]:
    cell = glc.unit_cell([2])
    corners = list(product([0, 1], repeat=d))  # first coordinate along the leg
    site = {r: cell.add_site([i/len(corners)]) for i, r in enumerate(corners)}
    model = glc.model(cell, spin=0.5)
    for r in corners:
        model.add_exchange(site[r], site[1 - r[0], *r[1:]], [r[0]], Fraction(1, d))
        for k in range(1, d):
            if r[k] == 0:
                model.add_exchange(site[r], site[*r[:k], 1, *r[k+1:]], [0], Fraction(1, d))
    calc = glc.ising(model, axes=neel(corners), order=4, algorithm="sites", arithmetic="rational")
    data[f"ladder{d}"] = {"E": calc.run().energy.coefficients_text}

# 3. Holes in a 6 x 6 cell of the square lattice. At order y² the energy is a sum over
# single bonds, each affected only by its neighbours, so holes more than three steps
# apart do not interact. The periodic images here are at least four steps apart.
square = list(product(range(6), repeat=2))
holes = {
    "bulk": [],
    "single": [(0, 0)],
    "near": [(0, 0), (1, 0)],
    "diagonal": [(0, 0), (1, 1)],
    "axial": [(0, 0), (2, 0)],
    "wall": [(x, y) for x, y in square if x == 0],
    "zigzag": [(x, y) for x, y in square if (x + y) % 6 in (0, 1)],
}
for name, empty in holes.items():
    cell = glc.unit_cell([6, 0], [0, 6], coordinates="cartesian")
    spins = [r for r in square if r not in empty]
    for r in spins:
        cell.add_site(r)
    model = glc.model(cell, spin=0.5)
    model.add_exchange(glc.neighbours(cell), Fraction(1, 2))
    calc = glc.ising(model, axes=neel(spins), order=2, algorithm="sites", arithmetic="rational")
    data[name] = {"E": calc.run().energy.coefficients_text,
                  "spins": len(spins), "holes": len(empty)}

with open("result.json", "w") as f:
    json.dump(data, f)
