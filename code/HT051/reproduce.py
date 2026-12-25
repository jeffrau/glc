"""Betts, Salevsky and Rogiers, J. Phys. A 14, 531 (1981). Vortices in the spin-1/2 XY model.

Triangular lattice with nearest neighbours, Eq. (1),
    H = -(J/2) Σ_<ij> (σˣ_i σˣ_j + σʸ_i σʸ_j) = -2J Σ_<ij> (Sˣ_i Sˣ_j + Sʸ_i Sʸ_j),  J = 1.
High-temperature series in K = J/k_B T for the energy per site through K¹², which gives the
density of vortices, and for the four correlations in the density of vortex-antivortex pairs,
Eq. (7), through K⁶. The paper has the pairs through K⁸.
"""
import json
from math import sqrt
import glc

cell = glc.unit_cell([1, 0], [1/2, sqrt(3)/2])
site = cell.add_site([0, 0])
model = glc.model(cell, spin=0.5)
for neighbour in [[1, 0], [0, 1], [-1, 1]]:
    model.add_exchange(site, site, neighbour, [[-2, 0, 0], [0, -2, 0], [0, 0, 0]])

# Order 13 in ln Z gives the energy through K¹².
# Both calculations have more than the default limit of 100,000 clusters.
calc = glc.high_temperature(model, order=13, symmetry=True, arithmetic="rational",
                            limits={"max_clusters": 40_000_000})
energy = calc.run(threads=8).energy

# A vortex and an antivortex on two triangles that share a bond, with the sites of Fig. 2:
#     4 --- 1        3 = (0, 0),   2 = (1, 0),
#      \   / \       4 = (-1, 1),  1 = (0, 1)
#       3 --- 2      in units of the lattice vectors.
# The bonds 3-2 and 4-1 are parallel. Products of two Pauli matrices on such a bond, left spin
# first. The factors 2 and 4 below are there because σ = 2S.
bond = cell.bond(site, site, [1, 0])
calc = glc.high_temperature(model, order=6, symmetry=True, limits={"max_clusters": 4_000_000})
calc.add_static_structure_factor({
    "x": glc.spin([2, 0, 0]),
    "xx": glc.bond_operator([bond], [[4, 0, 0], [0, 0, 0], [0, 0, 0]]),
    "xy": glc.bond_operator([bond], [[0, 4, 0], [0, 0, 0], [0, 0, 0]]),
    "yx": glc.bond_operator([bond], [[0, 0, 0], [4, 0, 0], [0, 0, 0]])})
result = calc.run(threads=8)
# The averages <AB> themselves. The product <A><B> is not subtracted.
correlations = {
    "x1 x2": result.correlation("x", "x", [1, 0]),
    "x2 x4": result.correlation("x", "x", [-2, 1]),
    "x1 x2 x3 x4": result.correlation("xx", "xx", [-1, 1]),
    "x1 y2 x3 y4": result.correlation("xy", "yx", [-1, 1]),
}

with open("result.json", "w") as f:
    json.dump({"energy": energy.coefficients_text,
               "correlations": {name: [c.real for c in series] for name, series in correlations.items()}}, f)
