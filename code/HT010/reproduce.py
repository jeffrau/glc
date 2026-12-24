"""Hyperkagome S=½, Table I. Per-spin log Z and uniform susceptibility in βJ."""
import json

import glc

# The twelve positions and 24 translated bonds follow HT039, Eq. (1).
positions = [
    [-0.5, 0.0, 0.5], [-0.25, 0.75, 0.5], [-0.5, 0.75, 0.25],
    [-0.25, 0.25, 0.0], [-0.5, 0.25, 0.75], [-0.25, 0.5, 0.75],
    [-0.75, 0.5, 0.25], [0.0, 0.5, 0.5], [0.0, 0.25, 0.25],
    [-0.75, 0.75, 0.0], [0.0, 0.0, 0.0], [-0.75, 0.0, 0.75],
]
cell = glc.unit_cell([1, 0, 0], [0, 1, 0], [0, 0, 1])
for p in positions:
    cell.add_site(p)
model = glc.model(cell, spin=0.5)
model.add_exchange(glc.neighbours(cell), 1)
# Higher orders exceed the default 100,000 symmetry orbits on this lattice.
calc = glc.high_temperature(model, order=13, symmetry=True, arithmetic="rational",
                            limits=dict(max_clusters=9_000_000))
calc.add_observable("mz", glc.spin("z"))  # Uniform susceptibility.
result = calc.run(threads=16)
with open("result.json", "w") as f:
    json.dump(result.to_dict(), f, allow_nan=False)
