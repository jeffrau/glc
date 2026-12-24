"""Sixth moment for FCC and a chain with two exchange ranges."""
import json
import glc

cell = glc.unit_cell([0, 1, 1], [1, 0, 1], [1, 1, 0])
cell.add_site([0, 0, 0])
data = {}
for spin in (0.5, 1, 1.5):
    for lattice in ("fcc", "line", "line+.5", "line-.5", "line+1"):
        if lattice == "fcc":
            model = glc.model(cell, spin=spin)
            model.add_exchange(glc.neighbours(cell), -2)
        else:
            model = glc.model()
            model.add_spin(spin)
            model.add_exchange(glc.neighbours(model.cell), -2)
            if lattice != "line":
                model.add_exchange(glc.neighbours(model.cell, shell=2), -2 * float(lattice[4:]))
        calc = glc.frequency_moments(model, order=6)
        calc.add_observable("z", glc.spin("z"))
        result = calc.run(threads=1)
        data[f"{spin},{lattice}"] = result["frequency_moments"]["covariance"]

with open("result.json", "w") as f:
    json.dump(data, f, allow_nan=False)
