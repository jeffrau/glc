"""Spin-half pyrochlore exchange in the local quantization frames."""
import glc, json
from itertools import combinations
from math import sqrt

with open("temperatures.json") as f:
    temperatures = json.load(f)

data = {}
jobs = [
    ('Chang_1_3', 3, [0.059, 0.023, 0.006, -0.029], 1.0),
    ('Chang_1_4', 4, [0.059, 0.023, 0.006, -0.029], 1.0),
    ('Ross_02_4', 4, [0.166, 0.05, 0.05, -0.14], 0.2),
    ('Ross_05_4', 4, [0.166, 0.05, 0.05, -0.14], 0.5),
    ('Ross_0_4', 4, [0.166, 0.05, 0.05, -0.14], 0.0),
    ('Ross_1_3', 3, [0.166, 0.05, 0.05, -0.14], 1.0),
    ('Ross_1_4', 4, [0.166, 0.05, 0.05, -0.14], 1.0),
    ('Thompson_1_3', 3, [0.023, 0.038, 0.007, -0.04], 1.0),
    ('Thompson_1_4', 4, [0.023, 0.038, 0.007, -0.04], 1.0),
]

gamma = [[0,0,1,2],[0,0,2,1],[1,2,0,0],[2,1,0,0]]
phase = [(1,0),(-.5,sqrt(3)/2),(-.5,-sqrt(3)/2)]
tetrahedra = [[(0,[0,0,0]),(1,[0,0,0]),(2,[0,0,0]),(3,[0,0,0])],
              [(0,[0,0,0]),(1,[-1,0,0]),(2,[0,-1,0]),(3,[0,0,-1])]]
kelvin_per_meV = 1.602176634e-22/1.380649e-23

limits = {"nlce_plan_sectors": True}
for name,order,exchange,lam in jobs:
    zz,pm,pp,zpm = exchange

    cell = glc.unit_cell([0,1,1],[1,0,1],[1,1,0],coordinates="fractional")
    sites = [cell.add_site(p) for p in ([0,0,0],[.5,0,0],[0,.5,0],[0,0,.5])]
    model = glc.model(cell,spin=.5)

    units = []
    for tet in tetrahedra:
        units.append([sites[i].at(offset) for i,offset in tet])
        for (i,a),(j,b) in combinations(tet,2):
            r,s = phase[gamma[i][j]]
            matrix = [[2*lam*(-pm+pp*r), -2*lam*pp*s, -2*lam*zpm*r],
                      [-2*lam*pp*s, 2*lam*(-pm-pp*r), -2*lam*zpm*s],
                      [-2*lam*zpm*r, -2*lam*zpm*s, zz]]
            bond = cell.bond(sites[i],sites[j],[y-x for x,y in zip(a,b)])
            model.add_exchange(bond,[[x*kelvin_per_meV for x in row] for row in matrix])
    calc = glc.nlce(model, expansion=glc.units(units), order=order, temperatures=temperatures[name],
                    arithmetic="double", solver="ed", limits=limits)
    data[name] = calc.run(threads=1).to_dict()

with open("result.json", "w") as f:
    json.dump(data, f, allow_nan=False)
