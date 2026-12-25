"""Tsirlin et al., Phys. Rev. B 82, 144426 (2010), arXiv:1008.1771, Sec. VI and Fig. 9.

Spin-1/2 ladder of BiCu2PO6 with Heisenberg exchange J S·S (J > 0 antiferromagnetic): J4 on
the rungs, J1 between neighbours on a leg, and J2 and J2' between second neighbours on a leg.
J2 and J2' alternate along each leg and across each rung, so the cell holds two rungs.
Energy of one triplet through second order in J1, J2 and J2' about isolated rungs, with J4 = 1.
"""
import json
import glc

cell = glc.unit_cell([1])
# Sites a and c lie on one leg, b and d on the other.
a, b, c, d = [cell.add_site([i/4]) for i in range(4)]
rungs = [cell.bond(a, b, [0]), cell.bond(c, d, [0])]
legs = [cell.bond(a, c, [0]), cell.bond(c, a, [1]),
        cell.bond(b, d, [0]), cell.bond(d, b, [1])]

data = []
# The six products of two couplings in second order need six choices of (J1, J2, J2').
for J1, J2, J2p in [(1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 1, 0), (1, 0, 1), (0, 1, 1)]:
    model = glc.model(cell, spin=0.5)
    model.add_exchange(rungs, 1)
    model.add_exchange(legs, J1)
    for site, J in [(a, J2), (b, J2p), (c, J2p), (d, J2)]:
        model.add_exchange(site, site, [1], J)

    calc = glc.local_product(model, blocks=[[a, b], [c, d]], order=2)
    calc.add_excitations()
    # States 0, 1, 2 are the triplet of rung (a, b) and 3, 4, 5 the same states of rung (c, d).
    # Keep the hopping of the first state, by the number of rungs it moves.
    hopping = [[2*shift[0] + j//3, [t.real for t in series]]
               for (i, j, shift), series in calc.run().hopping.items() if i == 0 and j in (0, 3)]
    data.append({"j": J1, "k": J2, "p": J2p, "hopping": hopping})  # letters used in reference.csv

with open("result.json", "w") as f:
    json.dump(data, f)
