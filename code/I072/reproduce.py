"""Zhitomirsky and Ueda, Phys. Rev. B 54, 9007 (1996), cond-mat/9603152. Spin-1/2 square
lattice, Eq. (1),

    H = J1 Σ_<ij> S_i·S_j + J2 Σ_<<ij>> S_i·S_j,
with first and second neighbours and J1 = 1. The ground-state energy per spin to second order
in the exchange between blocks, starting from singlets on
  dimers      the columnar pattern of Fig. 1(b)
  plaquettes  squares of four spins, Fig. 1(a)
All exchange inside a block is unperturbed. These are the dashed lines of Fig. 2.
"""
import json
import glc

# The ranges of J2/J1 are those of the two lines, in steps of 0.01.
data = {}
for name, height, first, last in [("dimer", 1, 19, 66), ("plaquette", 2, 20, 70)]:
    cell = glc.unit_cell([2, 0], [0, height])
    block = [cell.add_site([x, y]) for y in range(height) for x in range(2)]
    data[name] = {}
    for J2 in [i/100 for i in range(first, last + 1)]:
        model = glc.model(cell, spin=0.5)
        model.add_exchange(glc.neighbours(cell), 1)
        model.add_exchange(glc.neighbours(cell, shell=2), J2)
        result = glc.local_product(model, blocks=[block], order=2).run()
        data[name][J2] = result.energy.coefficients

with open("result.json", "w") as f:
    json.dump(data, f)
