"""Spin-one single-ion mode above saturation, in units of D."""
import json

import glc

sx, sy, sz = glc.spin_components()
q = [[i / 24] for i in range(13)]
data = {}
# The field term is +h Sz, so the vacuum has m = -1.
for sign, h in [(-1, 1.5), (1, 1.9)]:
    model = glc.model(field=[0, 0, -h])
    a = model.add_spin(1, onsite=sz**2)
    model.add_exchange(a, a, [1], sign)
    calc = glc.high_field(model, order=3)
    # The upper state is m = +1. Two m = 0 defects can occur virtually.
    calc.add_excitations(levels="all")
    data[sign] = calc.run(threads=1).band_branches(q)

with open("result.json", "w") as f:
    json.dump(data, f, allow_nan=False)
