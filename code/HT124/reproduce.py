"""Spin-half chains. Ch. I uses Jx = 2 S₋₁ and Jy = 2 S₁ in a field B along z."""
import json
import glc

cell = glc.unit_cell([1])
cell.add_site([0])
bonds = glc.neighbours(cell)
data = {}
# Each homogeneous polynomial has three arguments. Set the last to one
# and vary the first two over a triangular grid of its full degree.
for family, degree in [("log_partition", 11), ("susceptibility", 5), ("transverse", 5)]:
    transverse = family == "transverse"
    data[family] = {}
    for x in range(degree + 1):
        for y in range(degree + 1 - x):
            a, b, c = (2*x, 2*y, 0) if transverse else (x, y, 1)
            chain = glc.model(cell, spin=0.5, field=[0, 0, int(transverse)])
            if a or b or c:
                chain.add_exchange(bonds, [[a, 0, 0], [0, b, 0], [0, 0, c]])
            order = 11 if family == "log_partition" else 7
            calc = glc.high_temperature(chain, order=order, arithmetic="rational")
            if family != "log_partition":
                calc.add_observable("M", glc.spin("x" if transverse else "z"))
            result = calc.run(threads=1)
            key = "log_partition" if family == "log_partition" else "susceptibility"
            data[family][f"{x},{y}"] = result.to_dict()["series"][key + "_per_site"]["coefficients"]

with open("result.json", "w") as f:
    json.dump(data, f, allow_nan=False)
