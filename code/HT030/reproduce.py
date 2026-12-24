"""Kagome entropy as a function of energy, Eq. (1) and Figure 2."""
import json
from math import sqrt

import glc

# Three sites per primitive triangle and six nearest bonds per cell.
cell = glc.unit_cell([1, 0, 0], [0.5, sqrt(3)/2, 0], [0, 0, 2], dimension=2,
                     coordinates="fractional")
for p in ([0, 0], [0.5, 0], [0, 0.5]):
    cell.add_site(p)
model = glc.model(cell, spin=0.5)
model.add_exchange(glc.neighbours(cell), 2)
# Higher orders exceed the default 100,000 symmetry orbits on this lattice.
calc = glc.high_temperature(model, order=15, symmetry=True, arithmetic="rational",
                            limits=dict(max_clusters=40_000_000))
result = calc.run(threads=12)
logz = result.log_partition().to_numeric()
s = glc.entropy_energy_series(logz)
with open("result.json", "w") as f:
    json.dump(dict(logz=logz.coefficients, entropy=s.coefficients), f, allow_nan=False)
