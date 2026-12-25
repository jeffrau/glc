"""Knetter, Müller-Hartmann and Uhrig, J. Phys. Condens. Matter 12, 9069 (2000), cond-mat/0009402.

Modified spin-1/2 Shastry-Sutherland model for SrCu2(BO3)2, Eq. (1) and Fig. 1,
    H = J1 Σ_<ij> S_i·S_j + J2 Σ_<ik> S_i·S_k + J3 Σ_<il> S_i·S_l.
J1 forms horizontal and vertical dimers. Of two neighbouring dimers one points at the middle
of the other. J2 joins its near end, and J3 its far end, to both spins of the other.
Energy of one triplet through order 6 in x = J2/J1 at fixed J3/J2, about isolated dimers.
"""
import json
import glc

# The distance between the centres of neighbouring dimers is 1, as in the paper.
cell = glc.unit_cell([1, 1, 0], [-1, 1, 0], [0, 0, 3], dimension=2, coordinates="cartesian")
a, b = cell.add_site([-0.5, 0]), cell.add_site([0.5, 0])    # horizontal dimer
c, d = cell.add_site([1, -0.5]), cell.add_site([1, 0.5])    # vertical dimer
J2_bonds = glc.neighbours(cell)  # the shortest distance, 1/√2

ratios = [i/4 for i in range(-4, 5)]  # J3/J2
width = []
for ratio in ratios:
    model = glc.model(cell, spin=0.5)
    model.add_exchange(a, b, [0, 0], 1)
    model.add_exchange(c, d, [0, 0], 1)
    model.add_exchange(J2_bonds, 1)
    # a is the far end for the vertical dimer on the right, and b for the one on the left.
    for spin in (c, d):
        model.add_exchange(a, spin, [0, 0], ratio)
        model.add_exchange(b, spin, [-1, 1], ratio)
    # d is the far end for the horizontal dimer below, and c for the one above.
    for spin in (a, b):
        model.add_exchange(spin, d, [0, 1], ratio)
        model.add_exchange(spin, c, [-1, 0], ratio)

    # The exchange inside a dimer is the unperturbed part. The rest is multiplied by x.
    calc = glc.local_product(model, blocks=[[a, b], [c, d]], order=6)
    calc.add_excitations()
    # k = (0,0) and (π,0) in the paper's axes, in units of the reciprocal lattice vectors.
    center, edge = calc.run(threads=8).band_branches([[0, 0], [0.5, -0.5]])
    # At both momenta the triplets of the two dimers have the same energy.
    (low,), (high,) = center["branches"], edge["branches"]
    width.append([e - g for e, g in zip(high["energy"], low["energy"])])

with open("result.json", "w") as f:
    json.dump({"ratio": ratios, "width": width}, f)
