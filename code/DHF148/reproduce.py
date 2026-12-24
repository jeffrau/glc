"""Weakly coupled rung dimers with one polarized triplet per rung allowed."""
import json

import glc

data = []
for h in (.65, .8):  # Compare the field shift at fixed exchange.
    ladder = glc.model(field=[0, 0, h])
    a, b = ladder.add_spin(.5, [0]), ladder.add_spin(.5, [.5])
    ladder.add_exchange(a, b, [0], 1)
    legs = [bond.reversed() for bond in glc.neighbours(ladder.cell, shell=2)]
    ladder.add_exchange(legs, 1)
    calc = glc.local_product(ladder, blocks=[[a, b]], order=2)
    calc.add_two_particle()
    r = calc.run(threads=1)
    hops = [[d[0], [[z.real, z.imag] for z in c]] for (i, j, d), c in r.hopping.items()]
    pairs = [[a, b, d, [[z.real, z.imag] for z in c]]
             for (a, b, d), c in r.two_particle.interaction.items()]
    data.append([h, r.energy_per_cell.coefficients, hops, pairs, r.band_branches([[0], [.25], [.5]])])

with open("result.json", "w") as f:
    json.dump(data, f, allow_nan=False)
