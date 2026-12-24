"""FCC heat capacity per spin in the paramagnet, 2zJ=1 and D=0.1."""
import json
import glc
import numpy as np

_, _, sz = glc.spin_components()
cell = glc.unit_cell([0,1,1],[1,0,1],[1,1,0])
a = cell.add_site([0,0,0])
temperatures = [.55,.58,.62,.66,.70,.76,.82,.88,.96,1.04]
data = []
# A leaf with one spin insertion has zero expectation at zero field.
# Thus at most six sites contribute to any term of degree at most six.
for degree, radius in [(18, .82), (21, .96)]:
    nodes = np.polynomial.chebyshev.chebpts1(degree + 1)
    traces = []
    for u in radius * nodes:
        m = glc.model(cell, spin=1)
        m.set_onsite(a, -.1 * sz**2)
        m.add_exchange(glc.neighbours(cell), -float(u)/12)
        calc = glc.nlce(m, order=6, expansion=glc.sites(), temperatures=temperatures)
        traces.append(calc.run(threads=3).heat_capacity().values)
    data.append(dict(nodes=nodes.tolist(), radius=radius, traces=traces))

with open("result.json", "w") as f:
    json.dump(data, f, allow_nan=False)
