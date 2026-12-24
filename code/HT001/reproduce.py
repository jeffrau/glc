"""Baker et al., Eq. (3.5). Spin-half chain, K = beta J/2 and J = 2."""
import json

import glc

cell = glc.unit_cell([1])
cell.add_site([0])
model = glc.model(cell, spin=0.5)
model.add_exchange(glc.neighbours(cell), -4)  # -2 J S_i · S_j with K = beta.

# The two magnetic insertions cost two orders beyond the printed K^10.
free = glc.high_temperature(model, order=21, arithmetic="rational")
field = glc.high_temperature(model, order=12, arithmetic="rational")
field.add_observable("spin", glc.spin("z"))
data = dict(free=free.run(threads=3).to_dict(), field=field.run(threads=3).to_dict())

with open("result.json", "w") as f:
    json.dump(data, f, allow_nan=False)
