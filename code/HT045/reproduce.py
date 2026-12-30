"""Rogiers, Grundke and Betts (1979), Tables A1 and A2. Spin-½ XY with unit hopping."""
import glc
import json
from math import sqrt

data = {}
for name, v in [("square", [0, 1]), ("triangle", [1/2, sqrt(3)/2])]:
    cell = glc.unit_cell([1, 0], v)
    cell.add_site([0, 0])
    model = glc.model(cell, spin=0.5)
    model.add_exchange(glc.neighbours(cell), [[-2, 0, 0], [0, -2, 0], [0, 0, 0]])
    spin = {"x": glc.spin([2, 0, 0])}
    calc = glc.high_temperature(model, order=12, algorithm="abstract_graphs", arithmetic="rational")
    calc.add_static_structure_factor(spin)
    result = calc.run(threads=6)
    pairs = result.connected_correlations("x", "x")

    # The transverse magnetization is not conserved. Use its equal-time fourth cumulant.
    fourth = glc.high_temperature(model, order=9, arithmetic="quad", symmetry=True,
                                  limits={"max_clusters": 18_000_000, "max_local_workspace_bytes": 12*2**30})
    fourth.add_cumulants(spin, orders=[4])
    cumulant = fourth.run(threads=8).to_decimal_dict()["series"]["cumulant_0_4_per_site"]
    data[name] = {"c": result.variance("x").coefficients_text,
                  "fourth": list(map(str, cumulant["coefficients"])),
                  "pairs": [[d, list(map(str, row))] for d, row in pairs.items()]}

with open("result.json", "w") as f:
    json.dump(data, f)
