"""Table I. Second Rényi mutual information for the square-lattice XXZ model, Δ = 4."""
import json
import glc
import glc.experimental as ex

cell = glc.unit_cell([1, 0], [0, 1])
cell.add_site([0, 0])
model = glc.model(cell, spin=0.5)
model.add_exchange(glc.neighbours(cell), [[1, 0, 0], [0, 1, 0], [0, 0, 4]])
calc = glc.high_temperature(model, order=11, arithmetic="rational")

x, y = ([1, 0], 0.5), ([0, 1], 0.5)
line = ex.renyi_mutual_information(calc, planes=[x]).series(2)
corner = ex.renyi_mutual_information(calc, planes=[x, y]).series(2)
with open("result.json", "w") as f:
    json.dump({"line": line.coefficients_text, "corner": corner.coefficients_text}, f, indent=2, allow_nan=False)
