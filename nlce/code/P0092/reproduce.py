"""Smith et al., Fig. S4(b). Zero-field Ce2Sn2O7 heat capacity through seven tetrahedra.
Spin 1/2, H = sum of Jxy (Sx Sx + Sy Sy) + Jz Sz Sz over nearest neighbours.
"""
import csv
import json
from itertools import combinations
import numpy as np
import glc

cell = glc.unit_cell([0, 1, 1], [1, 0, 1], [1, 1, 0], coordinates="fractional")
sites = [cell.add_site(x) for x in ([0, 0, 0], [.5, 0, 0], [0, .5, 0], [0, 0, .5])]
down = [[0, 0, 0], [-1, 0, 0], [0, -1, 0], [0, 0, -1]]
shifts = [[[0, 0, 0]] * 4, down]
units = [[s.at(d) for s, d in zip(sites, tetra)] for tetra in shifts]

# Include the five obscured columns and the stated convergence temperature.
with open("reference.csv") as f:
    T = sorted(float(row["T"]) for row in csv.DictReader(f))
kB = 0.08617333262145  # meV/K
limits = dict(nlce_plan_sectors=True, nlce_sector_streaming=True,
              max_local_workspace_bytes=192 * 1024**3, max_support_workspace_bytes=2 * 1024**3)

data = {}
for label, Jxy in [("caption", -0.009), ("mean", (-0.008 - 0.009) / 2)]:
    model = glc.model(cell, spin=0.5)
    for tetra in shifts:
        for i, j in combinations(range(4), 2):
            bond = cell.bond(sites[i], sites[j], np.subtract(tetra[j], tetra[i]).tolist())
            model.add_exchange(bond, np.diag([Jxy, Jxy, 0.038]).tolist())
    calc = glc.nlce(model, expansion=glc.units(units), order=7, betas=[1/(kB*t) for t in T],
                    arithmetic="double", limits=limits)
    heat = calc.run(threads=1).heat_capacity()
    data[label] = [[x.real for x in row] for row in heat.increments]  # C/R per Ce

with open("result.json", "w") as f:
    json.dump(dict(T=T, increments=data), f)
