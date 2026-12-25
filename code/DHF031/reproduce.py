"""Singh and Huse, Phys. Rev. B 76, 180407(R) (2007). Spin-1/2 kagome antiferromagnet, Eq. (1),

    H = J Σ_<ij> S_i·S_j,  J = 1,
expanded about a covering of the lattice by dimers. The bonds of the dimers keep the strength J
and all others get λJ. The paper sums the series at λ = 1. There are three cases:
  honeycomb  the covering of Fig. 1, where hexagons that hold three dimers ("perfect
             hexagons") form a honeycomb lattice with 36 sites per cell
  stripe     as many perfect hexagons, in stripes. The paper refers to Nikolić and Senthil
             for this covering and does not draw it.
  finite     36 sites with periodic boundaries, which is one cell of the honeycomb covering
"""
import json
from math import sqrt
import glc

# Lattice vectors of the covering and its 18 dimers. Lengths are in units of 1/2 along x and
# √3/2 along y, so the neighbours of a site are at (±2, 0) and (±1, ±1).
# The first nine dimers have the order of the rows in Tables III and IV. The paper does not give
# this order, or which spin of a singlet comes first. Both are chosen here so that Table III agrees.
honeycomb = [(0, -8), (-12, -4)], [  # r1 and r2 of the paper
    # one perfect hexagon, centred at the origin
    [(2, 0), (1, -1)], [(-1, 1), (1, 1)], [(-1, -1), (-2, 0)],
    # dimers that join the two perfect hexagons
    [(4, 2), (3, 1)], [(1, -3), (0, -2)], [(-5, 1), (-3, 1)],
    # the other perfect hexagon
    [(6, 4), (5, 3)], [(3, 5), (5, 5)], [(3, 3), (2, 4)],
    # the pinwheel, and three dimers that touch no empty triangle
    [(-1, 5), (-2, 4)], [(-1, 3), (-3, 3)], [(-3, 5), (-4, 6)],
    [(-4, 2), (-5, 3)], [(-5, 5), (-7, 5)], [(-6, 4), (-7, 3)],
    [(4, -2), (3, -1)], [(1, 3), (0, 2)], [(-3, -1), (-5, -1)]]
stripe = [(4, -4), (18, 6)], [
    # two perfect hexagons
    [(-1, 1), (-2, 0)], [(1, 1), (2, 0)], [(-1, -1), (1, -1)],
    [(-9, -5), (-7, -5)], [(-9, -3), (-10, -4)], [(-7, -3), (-6, -4)],
    # the other dimers
    [(-9, 1), (-7, 1)], [(-4, 2), (-3, 1)], [(3, -1), (4, -2)], [(6, 0), (5, -1)],
    [(-5, 1), (-6, 0)], [(13, 1), (14, 0)], [(3, 3), (5, 3)], [(6, 4), (7, 3)],
    [(-7, -1), (-5, -1)], [(4, 2), (3, 1)], [(-3, -1), (-4, -2)], [(5, 1), (7, 1)]]

def expansion(covering, order, periodic=False):
    vectors, dimers = covering
    cell = glc.unit_cell(*[[x/2, y*sqrt(3)/2] for x, y in vectors])
    sites = {(x, y): cell.add_site([x/2, y*sqrt(3)/2]) for dimer in dimers for x, y in dimer}
    model = glc.model(cell, spin=0.5)
    for bond in glc.neighbours(cell):
        # On the finite cluster a bond that leaves the cell comes back on the other side.
        model.add_exchange(bond.a, bond.b, [0, 0] if periodic else bond.shift, 1)
    # The exchange inside a dimer is the unperturbed part. The rest is multiplied by λ.
    blocks = [[sites[r] for r in dimer] for dimer in dimers]
    return cell, sites, glc.local_product(model, blocks=blocks, order=order)

data = {}

# Table I: energy per site.
for name, covering in [("honeycomb", honeycomb), ("stripe", stripe), ("finite", honeycomb)]:
    cell, sites, calc = expansion(covering, order=5, periodic=name == "finite")
    data[name] = calc.run().energy.coefficients

# Table II: <S_i·S_j> on one bond of each type.
bonds = {
    "A": [(-1, 1), (1, 1)],    # strong, in a perfect hexagon
    "B": [(-1, 1), (-2, 0)],   # weak, in a perfect hexagon
    "C": [(1, -1), (0, -2)],   # weak, in an empty triangle and outside the hexagon
    "D": [(1, -3), (0, -2)],   # strong, between two empty triangles
}
for name, (i, j) in bonds.items():
    cell, sites, calc = expansion(honeycomb, order=3)
    calc.add_observable("S.S", glc.bond_operator([cell.bond(sites[i], sites[j], [0, 0])], 1))
    data[name] = calc.run().expectation("S.S", per="cell").coefficients

# Tables III and IV: energy of one triplet, as hopping between the first nine dimers.
cell, sites, calc = expansion(honeycomb, order=2)
calc.add_excitations()
result = calc.run()
# Three triplet states on each dimer give three equal copies. Keep the first.
data["hopping"] = [[i//3, j//3, shift[:2], [c.real for c in series]]
                   for (i, j, shift), series in result.hopping.items()
                   if i % 3 == j % 3 == 0 and i//3 < 9 and j//3 < 9]
# The lowest triplet at zero momentum.
data["gap"] = result.band_branches([[0, 0]])[0]["branches"][0]["energy"]

with open("result.json", "w") as f:
    json.dump(data, f)
