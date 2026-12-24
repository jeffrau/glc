"""Anisotropic checkerboard and the kagome limit with one free spin."""
import glc, json
from itertools import combinations
from math import sqrt

with open("temperatures.json") as f:
    temperatures = json.load(f)

data = {}
jobs = [
    ('clino_reduced_6', 6, 'clino_reduced', -0.1, 0),
    ('triangle0_6', 6, 'triangles', 0, 0),
    ('u025_5', 5, 'crossed', 0.25, 0.25),
    ('u05_5', 5, 'crossed', 0.5, 0.5),
    ('u075_5', 5, 'crossed', 0.75, 0.75),
    ('u0_5', 5, 'crossed', 0, 0),
    ('u1_5', 5, 'crossed', 1, 1),
    ('u1_6', 6, 'crossed', 1, 1),
    ('uclino_5', 5, 'crossed', -0.1, 0),
]

for name, order, geometry, jp, jpp in jobs:
    if geometry=="triangles":
        cell = glc.unit_cell([1,0],[.5,sqrt(3)/2],coordinates="fractional")
        d,a,b = [cell.add_site(p) for p in ([0,0],[.5,0],[0,.5])]
        model = glc.model(cell,spin=.5)
        model.add_exchange(glc.neighbours(cell),1)
        units = glc.units([[d,a,b],[d,a.at([-1,0]),b.at([0,-1])]])
    else:
        cell = glc.unit_cell([2,0],[0,2])
        a,b,c,d = [cell.add_site(p) for p in ([0,0],[1,0],[0,1],[1,1])]
        model = glc.model(cell,spin=.5)
        first = [(a,0,0),(b,0,0),(d,0,0),(c,0,0)]
        second = [(d,0,0),(c,1,0),(a,1,1),(b,0,1)]
        if geometry=="clino_reduced":
            # The second square has no active links to c.
            second.pop(1)
        for unit, coupling in [(first,jp),(second,jpp)]:
            for (s,i,k),(t,h,l) in combinations(unit,2):
                model.add_exchange(cell.bond(s,t,[h-i,l-k]), coupling if c in (s,t) else 1)
        units = glc.units([[s.at([i,k]) for s,i,k in unit] for unit in (first,second)])
    calc = glc.nlce(model, expansion=units, order=order, temperatures=temperatures[name],
                    arithmetic="double", solver="ed", limits={"nlce_plan_sectors": True})
    calc.add_observable("z",glc.spin("z"))
    data[name] = calc.run(threads=1).to_dict()

with open("result.json", "w") as f:
    json.dump(data, f, allow_nan=False)
