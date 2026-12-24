"""Rogiers et al., Tables 3 and 4. Spin-half XY model."""
import json
from math import sqrt
import glc

# Lattice, last log Z order, last transverse fluctuation order.
cells = {
    "chain": (glc.unit_cell([1]), 12, 12),
    "square": (glc.unit_cell([1,0], [0,1]), 12, 11),
    "triangle": (glc.unit_cell([1,0], [.5,sqrt(3)/2]), 13, 8),
    "diamond": (glc.unit_cell([0,1,1],[1,0,1],[1,1,0]), 12, 8),
    "sc": (glc.unit_cell([1,0,0],[0,1,0],[0,0,1]), 10, 7),
    "bcc": (glc.unit_cell([-1,1,1],[1,-1,1],[1,1,-1]), 10, 6),
    "fcc": (glc.unit_cell([0,1,1],[1,0,1],[1,1,0]), 10, 5),
}
data = {}
for name, (cell, n, m) in cells.items():
    cell.add_site([0,0,0])
    if name == "diamond":
        cell.add_site([.5,.5,.5])  # A quarter of the conventional cubic period.
    model = glc.model(cell, spin=0.5)
    model.add_exchange(glc.neighbours(cell), [[-2,0,0],[0,-2,0],[0,0,0]])
    # Translated clusters exceed the default 100,000 on the larger lattices.
    limits = dict(max_clusters=40_000_000)
    exact = glc.high_temperature(model, order=n, arithmetic="rational", symmetry=True, limits=limits)
    data[name+"_Z"] = exact.run(threads=6).log_partition().coefficients_text

    calc = glc.high_temperature(model, order=m, symmetry=True, limits=limits)
    calc.add_static_structure_factor({"x": glc.spin([2,0,0])})  # Pauli matrices in Eq. (7.3).
    data[name+"_Y"] = calc.run(threads=6).variance("x").coefficients

with open("result.json", "w") as f:
    json.dump(data, f, allow_nan=False)
