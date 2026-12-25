"""Matan et al., Nature Physics 6, 865 (2010), supplement, Fig. S3. Triplets in Rb2Cu3SnF12.

    H = Σ_<ij> [J_ij S_i·S_j + D_ij·(S_i × S_j)],  Eq. (1), spin 1/2,
on a kagome lattice with four different bonds J1 > J2 > J3 > J4. In the ground state the J1
bonds hold singlets, which form pinwheels. Each DM vector is proportional to the exchange on its
bond, with a component dp J_i in the plane, normal to the bond, and a component dz J_i along z.

Energies of one triplet to first order in everything except J1 S_i·S_j, with J1 = 1:
    flat   J4 = J2,         no DM interaction, where the bands have no dispersion
    a      J4 = 0.55 J1,    no DM interaction, panel (a)
    b      dz = 0.09,       panel (b)
    c      dz = 0.18,       panel (c)
    green  dz = dp = 0.18,  green lines in panel (c)
"""
import json
import numpy as np
import glc

J1, J2, J3 = 1, 0.95, 0.85

# Neighbouring spins are 1 apart. A cell holds one pinwheel, with its centre at the origin: a
# hexagon of spins, and a tip on each of its sides.
a1, a2 = np.array([4, 0]), np.array([2, 2*np.sqrt(3)])
cell = glc.unit_cell(a1.tolist(), a2.tolist(), coordinates="fractional")
corners = [[1, 0], [0, 1], [-1, 1], [-1, 0], [0, -1], [1, -1]]  # in units of a1/4 and a2/4
hexagon = [cell.add_site([x/4, y/4]) for x, y in corners]
tips = [cell.add_site([(x + u)/4, (y + v)/4])
        for (x, y), (u, v) in zip(corners, corners[1:] + corners[:1])]

def exchange(J, bond, dz, dp):
    """Matrix M with S_i·M·S_j = J S_i·S_j + D·(S_i × S_j). D points down and to the left."""
    x, y, _ = bond.vector
    Dx, Dy, Dz = -J*dp*y, J*dp*x, -J*dz
    return [[J, Dz, -Dy], [-Dz, J, Dx], [Dy, -Dx, J]]

# Fig. S3 is drawn through 45 points on the path Γ–M–K–Γ, with M = (1/2, 0) and K = (2/3, 1/3).
G, M, K = np.array([0, 0]), np.array([1/2, 0]), np.array([2/3, 1/3])
momenta = [G + (M - G)*i/14 for i in range(14)]
momenta += [M + (K - M)*i/10 for i in range(10)]
momenta += [K + (G - K)*i/20 for i in range(21)]

data = {}
for name, J4, dz, dp in [("flat", J2, 0, 0), ("a", 0.55, 0, 0), ("b", 0.55, 0.09, 0),
                         ("c", 0.55, 0.18, 0), ("green", 0.55, 0.18, 0.18)]:
    model = glc.model(cell, spin=0.5)
    unperturbed = {}
    for i in range(6):
        # All bonds run counterclockwise round their triangle, so its centre is on the left. The
        # pinwheel centres are inversion centres. D is therefore the same vector on opposite
        # bonds, which belong to different kinds of triangle: the z component is the same on all
        # bonds, and the one in the plane points to the centre of one kind and away from that of
        # the other. The paper describes the same pattern with the bonds of one kind reversed.
        # It does not say in which kind the z component points up. We take it down on all these
        # bonds. The opposite sign would change the energies only for dp ≠ 0.
        p = dp if i % 2 else -dp
        k = (i + 1) % 6
        dimer = cell.bond(hexagon[i], tips[i], [0, 0])
        term = model.add_exchange(dimer, exchange(J1, dimer, dz, p))
        unperturbed[term] = J1  # the DM interaction on this bond is part of the perturbation
        side = cell.bond(hexagon[k], hexagon[i], [0, 0])
        model.add_exchange(side, exchange(J2, side, dz, p))
        back = cell.bond(tips[i], hexagon[k], [0, 0])
        model.add_exchange(back, exchange(J4, back, dz, p))
        # J3 joins the tips of neighbouring pinwheels in a triangle of the other kind.
        link = cell.bond(tips[i], tips[(i + 2) % 6], corners[i])
        model.add_exchange(link, exchange(J3, link, dz, -p))

    calc = glc.local_product(model, blocks=[list(pair) for pair in zip(hexagon, tips)], order=1,
                             reference_exchanges=unperturbed)
    calc.add_excitations()
    bands = calc.run().band_branches([q.tolist() for q in momenta])
    # Six dimers with three triplet states each, in increasing order of energy.
    data[name] = [sorted(sum(branch["energy"]) for branch in point["branches"]
                         for _ in range(branch["multiplicity"])) for point in bands]

with open("result.json", "w") as f:
    json.dump(data, f)
