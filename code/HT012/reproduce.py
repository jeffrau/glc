"""XXZ chain, Appendix B. Unit-length spins with J=1, h=D=0."""
import json
from itertools import product

import glc

cell = glc.unit_cell([1])
a = cell.add_site([0])
data = {}
spins = [0.5, 1, 1.5, 2, 2.5]
for spin, delta in product(spins, [0, 0.5, -1, 1.5]):
    r = spin * (spin + 1)  # The paper uses unit-length spins.
    model = glc.model(cell, spin=spin)
    model.add_exchange(a, a, [1], [[1/r, 0, 0], [0, 1/r, 0], [0, 0, delta/r]])
    result = glc.high_temperature(model, order=7).run(threads=3)  # F = −log Z/β through β⁶.
    data[f"{spin},{delta}"] = result.log_partition().coefficients

with open("result.json", "w") as f:
    json.dump(data, f, indent=2, allow_nan=False)
