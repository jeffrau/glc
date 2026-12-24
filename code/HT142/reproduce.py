"""Breathing kagome log Z and uniform field derivatives per spin."""
import json
from math import sqrt
import glc

cell = glc.unit_cell([1, 0, 0], [0.5, sqrt(3)/2, 0], [0, 0, 3],
                     dimension=2, coordinates="fractional")
for site in ([0, 0], [0.5, 0], [0, 0.5]):
    cell.add_site(site)

# Seven exchange ratios determine all symmetric polynomials through degree 12.
data = {}
for up, down in [(1, 1), (1, 0), (2, 1), (3, 1), (3, 2), (4, 1), (4, 3)]:
    model = glc.model(cell, spin=0.5)
    for bond in glc.neighbours(cell):
        J = down if any(bond.shift) else up
        if J:
            model.add_exchange(bond, J)
    series = glc.high_temperature(model, order=12, field_order=4, arithmetic="rational",
                                  algorithm="abstract_graphs", limits={"max_clusters": 5000000})
    series.add_observable("z", glc.spin("z"))
    raw = series.run(threads=6).to_dict()["series"]
    names = ["log_partition", "field_derivative_2", "field_derivative_4"]
    data[f"{up},{down}"] = [raw[name + "_per_site"]["coefficients"] for name in names]

with open("result.json", "w") as file:
    json.dump(data, file)
