"""Honeycomb staggered dimers. J₁ = 1, Figs. 8 and 9."""
import json
from math import sqrt
import glc

cell = glc.unit_cell([1.5,sqrt(3)/2,0], [1.5,-sqrt(3)/2,0], [0,0,4], dimension=2)
a, b = cell.add_site([0,0]), cell.add_site([1,0])
data = {}
for j3, ratios in [(0, [.2,.3,.4,.5,.6,.7,.8,1.]), (.3, [.6])]:
    for ratio in ratios:
        model = glc.model(cell, spin=0.5)
        model.add_exchange(glc.neighbours(cell), 1)
        model.add_exchange(glc.neighbours(cell, shell=2), ratio)
        if j3:
            model.add_exchange(glc.neighbours(cell, shell=3), j3)
        calc = glc.local_product(model, blocks=[[a,b]], order=8, symmetry=True,
                                 limits=dict(max_clusters=2000000))
        data[f"J3={j3}_{ratio}"] = calc.run(threads=2).to_dict()

with open("result.json", "w") as f:
    json.dump(data, f, allow_nan=False)
