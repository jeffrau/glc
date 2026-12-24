"""Weak periodic reduction δh of the field on every other sawtooth valley."""
import json
import glc

data = []
for x in (0, 0.002, -0.002, 0.001, -0.001):
    model = glc.model()
    a, b, c, d = [model.add_spin(0.5, [i / 4], field=[0, 0, 6 - x * (i == 0)]) for i in range(4)]
    model.add_exchange(glc.neighbours(model.cell), 2)
    model.add_exchange([model.cell.bond(a, c, [0]), model.cell.bond(c, a, [1])], 1)
    # Scale the field difference with exchange to resolve the flat-band degeneracy.
    calc = glc.high_field(model, order=2, reference_fields=[[0, 0, 6]] * 4, algorithm="clusters")
    calc.add_excitations()
    data.append([x, calc.run(threads=1).band_branches([[0], [0.25], [0.5]])])

with open("result.json", "w") as f:
    json.dump(data, f, allow_nan=False)
