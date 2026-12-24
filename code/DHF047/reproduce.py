"""Bilayer Kitaev–Heisenberg model, bare dimer energy at 138 degrees."""
import json
import math
import glc

dimer = glc.block()
top, bottom = dimer.add_spin(.5), dimer.add_spin(.5)
dimer.add_exchange(top, bottom, 1)

model = glc.model(glc.unit_cell([1, 0], [0, 1]))
a, b = model.add_site(dimer), model.add_site(dimer)
theta = math.radians(138)
J, K = math.sin(theta), math.cos(theta)
for axis, shift in enumerate([[0, 0], [1, 0], [0, 1]]):
    # On an α bond, add K to the αα entry in both layers.
    exchange = [[J, 0, 0], [0, J, 0], [0, 0, J]]
    exchange[axis][axis] += K
    for layer in (top, bottom):
        model.add_exchange(a[layer], b[layer], shift, exchange)
calc = glc.local_product(model, order=8)
data = calc.run(threads=3).energy.coefficients

with open("result.json", "w") as f:
    json.dump(data, f, allow_nan=False)
