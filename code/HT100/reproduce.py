"""Free energy and longitudinal response of the nearest-neighbour XXZ model."""
import glc
import json
from math import sqrt

data = {}
for d in (1,2,3,"bcc","tri"):
    if d=="bcc":
        cell = glc.unit_cell([-1,1,1],[1,-1,1],[1,1,-1])
    elif d=="tri":
        cell = glc.unit_cell([1,0,0],[.5,sqrt(3)/2,0],[0,0,1],dimension=2)
    else:
        cell = glc.unit_cell([1,0,0],[0,1,0],[0,0,1],dimension=d)
    cell.add_site([0,0,0])
    for j in range(5):
        # K = 2J/kT. Each unordered bond carries Pauli exchange at eta = j/4.
        m = glc.model(cell,spin=.5)
        m.add_exchange(glc.neighbours(cell),[[-j,0,0],[0,-j,0],[0,0,-4]])
        c = glc.high_temperature(m,algorithm="abstract_graphs",order=7,arithmetic="rational")
        c.add_observable("z",glc.spin([0,0,2]))
        r = c.run(threads=1)
        data[f"{d},{j}"] = [r.energy.coefficients_text,
                             r.susceptibility("z").coefficients_text]

with open("result.json","w") as f:
    json.dump(data,f,allow_nan=False)
