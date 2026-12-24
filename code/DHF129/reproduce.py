"""Mixed-spin ladder. A uniform field selects the highest-weight doublet branch."""
import glc, json
from itertools import combinations

axes = [[int(i == j) for i in range(4)] for j in range(4)]
points = axes + [[a+b for a,b in zip(u,v)] for u,v in combinations(axes,2)]
points += [[.25,.125,.5,.75], [.5,.0625,.25,.5], [.125,.125,.625,.375]]
data = []
for h in (.125, .25):
    for values in points:
        model = glc.model(field=[0,0,h])
        a, b = model.add_spin(.5, [0]), model.add_spin(1, [.5])
        model.add_exchange(a, b, [0], 1)
        for (i,j), value in zip([(a,a), (b,b), (a,b), (b,a)], values):
            model.add_exchange(i, j, [1], value)
        calc = glc.local_product(model, blocks=[[a,b]], order=2)
        e = calc.run(threads=1).energy_per_cell.coefficients
        data.append([h, values, e])

with open("result.json", "w") as f:
    json.dump(data, f, indent=2, allow_nan=False)
