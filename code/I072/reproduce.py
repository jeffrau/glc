"""Figure 2. J₁=1, with all exchanges inside a singlet block held fixed."""
import glc
import json

data = {}
for name, height, first, last in [("dimer", 1, 19, 66), ("plaquette", 2, 20, 70)]:
    cell = glc.unit_cell([2, 0], [0, height], coordinates="cartesian")
    sites = [cell.add_site([x, y]) for y in range(height) for x in range(2)]
    for i in range(first, last+1):
        model = glc.model(cell, spin=0.5)
        model.add_exchange(glc.neighbours(cell), 1)
        model.add_exchange(glc.neighbours(cell, shell=2), i/100)
        c = glc.local_product(model, order=2, blocks=[sites])
        data[f"{name}_{i}"] = c.run(threads=1).energy.coefficients

with open("result.json", "w") as f:
    json.dump(data, f, indent=2, allow_nan=False)
