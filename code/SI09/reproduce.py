"""Longitudinal susceptibility with single-ion and exchange anisotropy."""
import glc
import json

sx, sy, sz = glc.spin_components()
sc = glc.unit_cell([1,0,0],[0,1,0],[0,0,1])
bcc = glc.unit_cell([-1,1,1],[1,-1,1],[1,1,-1])
fcc = glc.unit_cell([0,1,1],[1,0,1],[1,1,0])
data = {}
for name,cell in [("sc",sc),("bcc",bcc),("fcc",fcc)]:
    a = cell.add_site([0,0,0])
    for r in (0,.5,1):
        # Separate exchange powers at fixed D (J = j/8) using the homogeneous thermal coefficients.
        for j in range(-2,4):
            m = glc.model(cell,spin=1)
            m.set_onsite(a, -sz**2)
            m.add_exchange(glc.neighbours(cell),[[-2*(j/8)*r,0,0],[0,-2*(j/8)*r,0],[0,0,-2*(j/8)]])
            c = glc.high_temperature(m,order=6,symmetry=True)
            c.add_observable("spin",glc.spin("z"))
            v = c.run(threads=1)
            data[f"{name},{r},{j}"] = [v.susceptibility("spin").coefficients,v.energy.coefficients]
thermal = data

# Fixed-temperature coefficients in u = zJ/D with D = 1.
import numpy as np

cells = {
    "sc": glc.unit_cell([1,0,0], [0,1,0], [0,0,1]),
    "bcc": glc.unit_cell([-1,1,1], [1,-1,1], [1,1,-1]),
    "fcc": glc.unit_cell([0,1,1], [1,0,1], [1,1,0]),
}
betas = [.5, 1, 2]
samples = {}
for name, z in [("fcc", 12), ("bcc", 8), ("sc", 6)]:
    cell = cells[name]
    site = cell.add_site([0,0,0])
    for ratio in (0, .5, 1):
        values = []
        for size, radius in [(18, .56), (22, .66), (0, 0)]:
            grid = radius * np.polynomial.chebyshev.chebpts1(size) if size else [-.13, .21]
            rows = []
            for u in grid:
                m = glc.model(cell, spin=1)
                m.set_onsite(site, -sz**2)
                m.add_exchange(glc.neighbours(cell), (-2 * u / z * np.diag([ratio, ratio, 1])).tolist())
                c = glc.nlce(m, expansion=glc.cells(), order=5, betas=betas,
                             symmetry=True, arithmetic="double")
                c.add_observable("z", glc.spin("z"))
                rows.append([u, c.run(threads=3).susceptibility("z").values])
            values.append([radius, rows])
        samples[f"{name},{ratio}"] = values
data = dict(thermal=thermal, samples=samples)

with open("result.json", "w") as f:
    json.dump(data, f, allow_nan=False)
