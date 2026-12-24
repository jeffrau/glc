"""One triplet on orthogonal dimers, with J = 1 and expansion variable J′/J."""
import json

import glc

cell = glc.unit_cell([2, 0, 0], [1, 1, 0], [0, 0, 3], dimension=2, coordinates="fractional")
a, b, c, d = [cell.add_site(r) for r in ([0, 0], [0.5, 0], [0.5, 0.5], [1, -0.5])]
model = glc.model(cell, spin=0.5)
model.add_exchange(a, b, [0, 0], 1)
model.add_exchange(c, d, [0, 0], 1)
model.add_exchange(glc.neighbours(cell), 1)  # Eight weak square edges per cell.

calc = glc.local_product(model, blocks=[[a, b], [c, d]], order=10,
                         # The orthogonal-dimer supports exceed the 100,000 cluster default.
                         limits=dict(max_clusters=500_000))
calc.add_excitations()  # Keep both dimer orientations and all three spin projections.
result = calc.run(threads=6)  # Parallelize the cluster calculations.
with open("result.json", "w") as f:
    json.dump(result.to_dict(), f, allow_nan=False)
