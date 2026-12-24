"""Bullock, Tables I–III. Néel expansion in the transverse exchange β."""
import json
import glc

cells = {
    "chain": glc.unit_cell([1]),
    "square": glc.unit_cell([1,0], [0,1]),
    "sc": glc.unit_cell([1,0,0], [0,1,0], [0,0,1]),
    "bcc": glc.unit_cell([-1,1,1], [1,-1,1], [1,1,-1]),
}
# Rotate the B sublattice by π about x. The staggered moment becomes uniform.
exchange = [[1,0,0], [0,-1,0], [0,0,-1]]
zz = [[0,0,0], [0,0,0], [0,0,-1]]  # Physical longitudinal bond in the rotated frame.

data = {}
for name, cell in cells.items():
    cell.add_site([0,0,0])
    edges = glc.neighbours(cell)
    for s in [0.5, 1, 1.5, 2, 2.5]:
        model = glc.model(cell, spin=s)
        model.add_exchange(edges, exchange)
        # One expectation per site expansion. Measure Table II directly on the bonds.
        row = {}
        for key, probe in [("moment", glc.spin("z")), ("zz", glc.bond_operator(edges, zz))]:
            calc = glc.ising(model, axes=[[0,0,1]], order=4, algorithm="sites")
            calc.add_observable(key, probe)
            r = calc.run()
            row[key] = r.expectation(key).coefficients
        row["energy"] = r.energy.coefficients
        data[f"{name}_{s}"] = row

with open("result.json", "w") as f:
    json.dump(data, f, allow_nan=False)
