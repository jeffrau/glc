"""Nearest-neighbour FCC XY series in K with unit hopping."""
import json
import glc

cell = glc.unit_cell([0,1,1], [1,0,1], [1,1,0])
cell.add_site([0,0,0])
model = glc.model(cell, spin=0.5)
model.add_exchange(glc.neighbours(cell), [[-2,0,0],[0,-2,0],[0,0,0]])
calc = glc.high_temperature(model, order=10, symmetry=True, arithmetic="rational",
                            limits=dict(max_clusters=24_000_000))
r = calc.run(threads=10)
with open("result.json", "w") as f:
    json.dump({"fcc": dict(logZ=r.log_partition().coefficients_text, C=r.heat_capacity().coefficients_text)}, f)
