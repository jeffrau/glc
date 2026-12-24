"""High-field resonance in D units, with a common exchange multiplier."""
import json

import glc

sx, sy, sz = glc.spin_components()
data = {"edge": []}
# A triangular grid resolves ten cubic monomials. Last two directions use
# the ratios in Eqs. (12) and (13)–(14), respectively.
directions = [(i/4, j/4, 1) for i in range(1, 5) for j in range(1, 6-i)]
directions += [(0.11, 0.62, 0.83), (0.7, 0.3, 0.9),
               (0.2/7.72, 0.2/7.72, 1.86/7.72), (0.34/8.9, 0.34/8.9, 1.82/8.9)]
axes = [[1,0,0], [0,1,0], [0,0,1]]
for direction in directions:
    cell = glc.unit_cell(*axes)
    a = cell.add_site([0, 0, 0])
    model = glc.model(cell, spin=1, field=[0, 0, -3.5])
    model.set_onsite(a, sz**2)
    for axis, coupling in zip(axes, direction):
        model.add_exchange(a, a, axis, coupling)
    calc = glc.high_field(model, order=3)
    calc.add_excitations(levels="all")
    bands, = calc.run(threads=1).band_branches([[0, 0, 0]])
    data["edge"].append([direction, bands])

# Assess propagation of the on-site double independently along a single chain.
chain = glc.model(field=[0, 0, -3.5])
site = chain.add_spin(1, onsite=sz**2)
chain.add_exchange(site, site, [1], 1)
calc = glc.high_field(chain, order=3)
calc.add_excitations(levels="all")
data["chain"] = calc.run(threads=1).band_branches([[j/24] for j in range(13)])

with open("result.json", "w") as f:
    json.dump(data, f, allow_nan=False)
