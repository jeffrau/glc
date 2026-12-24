"""Antiferromagnetic checkerboard with one crossed square per two sites."""
import glc, json
from itertools import combinations
from math import sqrt

with open("temperatures.json") as f:
    temperatures = json.load(f)

data = {}
jobs = [
    ('same_grid_4_n6', 6, 1, 1),
    ('uniform_0_n5', 5, 1, 0),
    ('uniform_1_n5', 5, 1, 0.25),
    ('uniform_2_n5', 5, 1, 0.5),
    ('uniform_3_n5', 5, 1, 0.75),
    ('uniform_4_n5', 5, 1, 1),
    ('uniform_5_n5', 5, 0.75, 1),
    ('uniform_6_n5', 5, 0.5, 1),
    ('uniform_7_n5', 5, 0.25, 1),
]

for name, order, J, diagonal in jobs:
    cell = glc.unit_cell([1,1],[-1,1])
    a = cell.add_site([0,0])
    b = cell.add_site([1,0])
    model = glc.model(cell,spin=.5)
    sites = [(a,0,0), (b,0,0), (a,1,0), (b,0,1)]
    for (s,i,k),(t,h,l) in combinations(sites,2):
        model.add_exchange(cell.bond(s,t,[h-i,l-k]), diagonal if s==t else J)
    squares = glc.units([[a, b, a.at([1,0]), b.at([0,1])]])
    calc = glc.nlce(model, expansion=squares, order=order, temperatures=temperatures[name],
                    arithmetic="double", solver="ed", limits={"nlce_plan_sectors": True})
    calc.add_observable("uniform",glc.spin("z"))
    data[name] = calc.run(threads=2).to_dict()

with open("result.json", "w") as f:
    json.dump(data, f, allow_nan=False)
