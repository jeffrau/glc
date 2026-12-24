"""Spin-one chain. Measure energy in A and expand in J/A."""
import json
import glc
import numpy as np

sx, sy, sz = glc.spin_components()

def chain(e, exchange):
    m = glc.model()
    m.add_spin(1, onsite=sz**2 + e * (sx**2 - sy**2))
    m.add_exchange(glc.neighbours(m.cell), -exchange)
    return m

data = {"particles": {}, "heat": {}, "thermal": {}}
for e in (0, .125, .2, .25):
    c = glc.local_product(chain(e, 1), order=3)
    c.add_excitations(levels="all")
    r = c.run(threads=1)
    points = [[i / 24] for i in range(13)]  # k = iπ/12
    data["particles"][str(e)] = [r.energy.coefficients, r.band_branches(points)]

c = glc.local_product(chain(0, 1), order=3)
c.add_static_response(glc.spin("x"))
data["zero"] = c.run(threads=1).static_response().susceptibility.coefficients

for alpha in (5, -5, -7.5, -10):
    c = glc.high_temperature(chain(0, 1/alpha), order=4)
    data["heat"][str(alpha)] = c.run(threads=1).energy.coefficients

# At fixed temperature, three exchange factors touch at most four sites.
temps = [i/40 for i in range(4, 81)]
for e in (0, .2):
    samples = []
    for size, radius in [(18, .085), (24, .10), (0, 0)]:
        grid = radius * np.polynomial.chebyshev.chebpts1(size) if size else [-.037, .022]
        rows = []
        for u in grid:
            c = glc.nlce(chain(e, u), expansion=glc.cells(), order=4, temperatures=temps)
            for axis in "xyz":
                c.add_observable(axis, glc.spin(axis))
            r = c.run(threads=1)
            rows.append([u, r.log_partition().values, r.heat_capacity().values,
                         *(r.susceptibility(a).values for a in "xyz")])
        samples.append([radius, rows])
    data["thermal"][str(e)] = samples
with open("result.json", "w") as f:
    json.dump(data, f, allow_nan=False)
