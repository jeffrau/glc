"""Harris, Eqs. (5.27a)–(5.29). Alternating spin-half chain in J′/J."""
import json

import glc

cell = glc.unit_cell([1])
# Use the dimer cell as the origin for both spins.
a, b = cell.add_site([0]), cell.add_site([0])
model = glc.model(cell, spin=0.5)
model.add_exchange(a, b, [0], 1)  # The isolated triplet costs 2J in Harris's units.
model.add_exchange(b, a, [1], 1)  # Weak link to the next dimer.

limits = {}
data = {}
for mode in ("compact", "full"):
    if mode == "full":  # Repeat without basis and graph reductions.
        limits.update(compact_states=False, selection_rules=False,
                      split_components=False, local_graphs=False)
    calc = glc.local_product(model, blocks=[[a, b]], order=3, limits=limits)
    calc.add_excitations()
    result = calc.run(threads=3)
    # Four momenta separate the four cosine harmonics.
    bands = result.band_branches([[0], [0.5], [0.25], [1/6]])
    hops = [[i, j, d, [[z.real, z.imag] for z in amplitudes]]
            for (i, j, d), amplitudes in result.hopping.items()]
    data[mode] = dict(ground=result.energy_per_cell.coefficients,
                      bands=bands, hopping=hops)

with open("result.json", "w") as f:
    json.dump(data, f, indent=2, allow_nan=False)
