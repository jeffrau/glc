"""Transverse susceptibility and heat of the easy-plane magnet."""
import glc
import json

sx, sy, sz = glc.spin_components()
fcc = glc.unit_cell([0,1,1],[1,0,1],[1,1,0])
data = {}
a = fcc.add_site([0,0,0])
# Separate exchange powers at fixed D (J = j/8) using the homogeneous thermal coefficients.
for j in range(-3,4):
    m = glc.model(fcc,spin=1)
    m.set_onsite(a, sz**2)
    m.add_exchange(glc.neighbours(fcc),-2*(j/8))
    c = glc.high_temperature(m,order=7,symmetry=True)
    c.add_observable("spin",glc.spin("x"))
    v = c.run(threads=1)
    # Rotate only the probe to test the first-order anisotropy sum rule.
    z = glc.high_temperature(m,order=7,symmetry=True)
    z.add_observable("z",glc.spin("z"))
    data[f"fcc,{j}"] = [v.susceptibility("spin").coefficients,v.energy.coefficients,
                       z.run(threads=1).susceptibility("z").coefficients]
thermal = data

# Fixed-temperature coefficients in u = zJ/D with D = 1.
import numpy as np

cell = glc.unit_cell([0, 1, 1], [1, 0, 1], [1, 1, 0])
site = cell.add_site([0, 0, 0])
betas = [.5, 1, 2]
samples = []
for size, radius in [(18, .56), (22, .66), (0, 0)]:
    grid = radius * np.polynomial.chebyshev.chebpts1(size) if size else [-.13, .21]
    rows = []
    for u in grid:
        m = glc.model(cell, spin=1)
        m.set_onsite(site, sz**2)
        m.add_exchange(glc.neighbours(cell), -2 * u / 12)
        c = glc.nlce(m, expansion=glc.cells(), order=5, betas=betas,
                     symmetry=True, arithmetic="double")
        c.add_observable("x", glc.spin("x"))
        r = c.run(threads=3)
        rows.append([u, r.susceptibility("x").values, r.heat_capacity().values])
    samples.append([radius, rows])
fcc_grid = samples
# Appendix A. Include independent short-range geometries.
from math import sqrt

cells = [
    ("chain", 2, glc.unit_cell([1])),
    ("square", 4, glc.unit_cell([1,0], [0,1])),
    ("tr", 6, glc.unit_cell([1,0], [.5, sqrt(3)/2])),
    ("sc", 6, glc.unit_cell([1,0,0], [0,1,0], [0,0,1])),
    ("bcc", 8, glc.unit_cell([-1,1,1], [1,-1,1], [1,1,-1])),
]
additional = {}
for name, z, cell in cells:
    site = cell.add_site([0]*({"chain":1,"square":2,"tr":2}.get(name,3)))
    samples = []
    for size, radius in [(22, .35), (26, .42), (0, 0)]:
        grid = radius * np.polynomial.chebyshev.chebpts1(size) if size else [-.13, .21]
        rows = []
        for u in grid:
            m = glc.model(cell, spin=1)
            m.set_onsite(site, sz**2)
            m.add_exchange(glc.neighbours(cell), -2 * u / z)
            c = glc.nlce(m, expansion=glc.cells(), order=5, betas=betas,
                         symmetry=True, arithmetic="double")
            c.add_observable("x", glc.spin("x"))
            r = c.run(threads=3)
            rows.append([u, r.susceptibility("x").values, r.heat_capacity().values])
        samples.append([radius, rows])
    additional[name] = samples

# Take the zero-temperature limit on the product branch.
from math import sqrt

fcc = glc.unit_cell([0,1,1],[1,0,1],[1,1,0])
tr = glc.unit_cell([1,0],[.5,sqrt(3)/2])
data = {}
for name,cell,z in [("fcc",fcc,12),("tr",tr,6)]:
    a = cell.add_site([0,0,0])
    m = glc.model(cell,spin=1)
    m.set_onsite(a, sz**2)  # D = 1 selects the m = 0 vacuum.
    # Eq. (1) counts both directions. Set the row sum J(0) to one.
    m.add_exchange(glc.neighbours(cell),-2/z)
    c = glc.local_product(m,order=5,symmetry=True)
    c.add_static_response(glc.spin("x"))
    data[name] = c.run(threads=1).static_response().susceptibility.coefficients
data = dict(thermal=thermal, samples=fcc_grid, additional=additional, zero=data)

with open("result.json", "w") as f:
    json.dump(data, f, allow_nan=False)
