"""Singh and Huse, Phys. Rev. B 77, 144415 (2008), Eqs. (2)-(7).

Spin-1/2 Heisenberg antiferromagnet on the kagome lattice, H = J Σ_<ij> S_i·S_j with J = 1, expanded
about the covering of the lattice by dimers in Fig. 1. The cell has 36 sites. The bonds of the
dimers keep the strength J and all others get λJ. Series in λ for
  Eqs. (2), (5)   the ground-state energy per site
  Eqs. (3), (4)   <S_i·S_j> on a strong bond (A) and a weak bond (B) of a perfect hexagon
  Eqs. (6), (7)   the energy of the lowest triplet at zero momentum, the spin gap
Eqs. (5) and (7) are for the 36-site cluster, one cell with periodic boundaries. The others are for
the infinite lattice.
"""
import json
from math import sqrt
import glc

# Lattice vectors of the covering and its 18 dimers. Lengths are in units of 1/2 along x and
# √3/2 along y, so the neighbours of a site are at (±2, 0) and (±1, ±1).
vectors = [(0, -8), (-12, -4)]  # r1 and r2 of the paper
dimers = [
    # a perfect hexagon, which holds three dimers, centred at the origin
    [(2, 0), (1, -1)], [(-1, 1), (1, 1)], [(-1, -1), (-2, 0)],
    # the other perfect hexagon, centred at (4, 4)
    [(6, 4), (5, 3)], [(3, 5), (5, 5)], [(3, 3), (2, 4)],
    # Light Bridging Dimers, which join two empty triangles
    [(4, 2), (3, 1)], [(1, -3), (0, -2)], [(-5, 1), (-3, 1)],
    # Heavy Bridging Dimers
    [(4, -2), (3, -1)], [(1, 3), (0, 2)], [(-3, -1), (-5, -1)],
    # the pinwheel, centred at (-4, 4)
    [(-1, 5), (-2, 4)], [(-1, 3), (-3, 3)], [(-3, 5), (-4, 6)],
    [(-4, 2), (-5, 3)], [(-5, 5), (-7, 5)], [(-6, 4), (-7, 3)]]

cell = glc.unit_cell(*[[x/2, y*sqrt(3)/2] for x, y in vectors])
sites = {(x, y): cell.add_site([x/2, y*sqrt(3)/2]) for dimer in dimers for x, y in dimer}

def expansion(order, periodic=False):
    model = glc.model(cell, spin=0.5)
    for bond in glc.neighbours(cell):
        # On the finite cluster a bond that leaves the cell comes back on the other side.
        model.add_exchange(bond.a, bond.b, [0, 0] if periodic else bond.shift, 1)
    # The exchange inside a dimer is the unperturbed part. The rest is multiplied by λ.
    blocks = [[sites[r] for r in dimer] for dimer in dimers]
    # Up to 1.6 million clusters contribute, above the default limit of 100,000.
    return glc.local_product(model, blocks=blocks, order=order, limits={"max_clusters": 5_000_000})

data = {}
for name, periodic in [("kagome_bulk", False), ("kagome_finite", True)]:
    energy = expansion(8, periodic).run(threads=8).energy.coefficients
    calc = expansion(7, periodic)
    calc.add_excitations()
    # The lowest branch at zero momentum, a pair of triplets.
    branches = calc.run(threads=8).band_branches([[0, 0]])[0]["branches"]
    data[name] = {"energy": energy, "gap": branches[0]["energy"]}

# The two perfect hexagons of the cell differ from λ⁸ on. The pinwheel has two states, which
# interchange them, and the paper does not say which one it used. The hexagon taken here is inferred
# from the printed coefficient of λ⁸ for bond A.
for name, order, i, j in [("bond_A", 8, (3, 5), (5, 5)), ("bond_B", 6, (5, 5), (6, 4))]:
    calc = expansion(order)
    calc.add_observable("S.S", glc.bond_operator([cell.bond(sites[i], sites[j], [0, 0])], 1))
    result = calc.run(threads=8)
    data["kagome_bulk"][name] = result.expectation("S.S", per="cell").coefficients

with open("result.json", "w") as f:
    json.dump(data, f)
