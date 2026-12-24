"""Isotropic spin-one ferromagnets at β=1. Expand only in u=βJ."""
import glc
import json
import math
import numpy as np

_, _, sz = glc.spin_components()
lattices = {
    "fcc": (12, glc.unit_cell([0,1,1],[1,0,1],[1,1,0])),
    "bcc": (8, glc.unit_cell([-1,1,1],[1,-1,1],[1,1,-1])),
    "sc": (6, glc.unit_cell([1,0,0],[0,1,0],[0,0,1])),
}
data = []
# At most five sites can be touched by four connected interactions.
for name, (z, cell) in lattices.items():
    a = cell.add_site([0,0,0])
    for x, y in [(.5,0), (1.5,0), (.5,.75), (1.5,1.25)]:
        p = 2*math.sinh(y)/(math.exp(-x) + 2*math.cosh(y))
        for degree, span in [(16,.41), (20,.50)]:
            nodes = np.polynomial.chebyshev.chebpts1(degree + 1)
            samples = []
            for u in nodes * (span / (2*z)):
                model = glc.model(cell, spin=1)
                # External field is y−2zuM. Start with M=p and correct feedback in the series.
                model.set_onsite(a, -x * sz**2 - float(y-2*z*u*p)*sz)
                model.add_exchange(glc.neighbours(cell), -2*float(u))
                calc = glc.nlce(model, order=5, expansion=glc.sites(), betas=[1.])
                if y:
                    calc.add_expectation("z", glc.spin("z"))
                    observable = calc.run(threads=3).expectation("z")
                else:
                    calc.add_observable("z", glc.spin("z"))
                    observable = calc.run(threads=3).susceptibility("z")
                samples.append([v[0] for v in observable.values])
            data.append(dict(name=name, z=z, x=x, y=y, span=span, nodes=nodes.tolist(), samples=samples))

with open("result.json", "w") as f:
    json.dump(data, f, allow_nan=False)
