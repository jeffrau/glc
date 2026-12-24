"""Square-lattice hard-core bosons. Separate hopping and chemical potential in log Z."""
import json
import glc

cell = glc.unit_cell([1, 0], [0, 1])
cell.add_site([0, 0])
data = {}
# Fix μ = 1. Through β⁸ log Z is a polynomial of degree four in t².
for t in range(5):
    model = glc.model(cell, spin=0.5, field=[0, 0, 1])
    model.add_exchange(glc.neighbours(cell), [[-2*t, 0, 0], [0, -2*t, 0], [0, 0, 0]])
    calc = glc.high_temperature(model, order=8, arithmetic="rational", symmetry=True)
    result = calc.run(threads=4)
    data[t] = result.log_partition().coefficients_text

with open("result.json", "w") as f:
    json.dump(data, f, allow_nan=False)
