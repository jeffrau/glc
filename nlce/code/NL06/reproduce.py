"""Spin-half pyrochlore exchange in the local quantization frames."""
import glc, json
from itertools import combinations
from math import sqrt

with open("temperatures.json") as f:
    temperatures = json.load(f)

data = {}
jobs = [
    ('d100_h02_n3_base', 3, [1, 0, 0], 0.2),
    ('d100_h02_n4_base', 4, [1, 0, 0], 0.2),
    ('d100_h05_n3_base', 3, [1, 0, 0], 0.5),
    ('d100_h1_n3_base', 3, [1, 0, 0], 1.0),
    ('d100_h3_n3_base', 3, [1, 0, 0], 3.0),
    ('d100_h5_n3_base', 3, [1, 0, 0], 5.0),
    ('d110_h02_n3_base', 3, [1, 1, 0], 0.2),
    ('d110_h05_n3_base', 3, [1, 1, 0], 0.5),
    ('d110_h1_n3_base', 3, [1, 1, 0], 1.0),
    ('d110_h3_n3_base', 3, [1, 1, 0], 3.0),
    ('d110_h5_n3_base', 3, [1, 1, 0], 5.0),
    ('d111_h02_n3_base', 3, [1, 1, 1], 0.2),
    ('d111_h05_n3_base', 3, [1, 1, 1], 0.5),
    ('d111_h1_n3_base', 3, [1, 1, 1], 1.0),
    ('d111_h3_n3_base', 3, [1, 1, 1], 3.0),
    ('d111_h5_n3_base', 3, [1, 1, 1], 5.0),
    ('d100_h02_n3_hi', 3, [1, 0, 0], 0.2000005),
    ('d100_h02_n3_lo', 3, [1, 0, 0], 0.19999950000000002),
    ('d100_h1_n3_hi', 3, [1, 0, 0], 1.0000005),
    ('d100_h1_n3_lo', 3, [1, 0, 0], 0.9999995),
    ('d100_h3_n3_hi', 3, [1, 0, 0], 3.0000005),
    ('d100_h3_n3_lo', 3, [1, 0, 0], 2.9999995),
    ('d100_h5_n3_hi', 3, [1, 0, 0], 5.0000005),
    ('d100_h5_n3_lo', 3, [1, 0, 0], 4.9999995),
    ('d110_h02_n3_hi', 3, [1, 1, 0], 0.2000005),
    ('d110_h02_n3_lo', 3, [1, 1, 0], 0.19999950000000002),
    ('d110_h1_n3_hi', 3, [1, 1, 0], 1.0000005),
    ('d110_h1_n3_lo', 3, [1, 1, 0], 0.9999995),
    ('d110_h3_n3_hi', 3, [1, 1, 0], 3.0000005),
    ('d110_h3_n3_lo', 3, [1, 1, 0], 2.9999995),
    ('d110_h5_n3_hi', 3, [1, 1, 0], 5.0000005),
    ('d110_h5_n3_lo', 3, [1, 1, 0], 4.9999995),
    ('d111_h02_n3_hi', 3, [1, 1, 1], 0.2000005),
    ('d111_h02_n3_lo', 3, [1, 1, 1], 0.19999950000000002),
    ('d111_h1_n3_hi', 3, [1, 1, 1], 1.0000005),
    ('d111_h1_n3_lo', 3, [1, 1, 1], 0.9999995),
    ('d111_h3_n3_hi', 3, [1, 1, 1], 3.0000005),
    ('d111_h3_n3_lo', 3, [1, 1, 1], 2.9999995),
    ('d111_h5_n3_hi', 3, [1, 1, 1], 5.0000005),
    ('d111_h5_n3_lo', 3, [1, 1, 1], 4.9999995),
]

gamma = [[0,0,1,2],[0,0,2,1],[1,2,0,0],[2,1,0,0]]
phase = [(1,0),(-.5,sqrt(3)/2),(-.5,-sqrt(3)/2)]
tetrahedra = [[(0,[0,0,0]),(1,[0,0,0]),(2,[0,0,0]),(3,[0,0,0])],
              [(0,[0,0,0]),(1,[-1,0,0]),(2,[0,-1,0]),(3,[0,0,-1])]]
kelvin_per_meV = 1.602176634e-22/1.380649e-23

zz,pm,pp,zpm = .17,.05,.05,-.14
lam = 1
limits = dict(nlce_plan_sectors=True,nlce_sector_streaming=True,max_local_workspace_bytes=8589934592)
# Full precision projections for the three field axes.
frames = {(1, 0, 0): [[-3.527265229607777, 0.0, 1.0392304845413265], [-3.527265229607777, 0.0, 1.0392304845413265], [3.527265229607777, 0.0, -1.0392304845413265], [3.527265229607777, 0.0, -1.0392304845413265]], (1, 1, 0): [[-1.2470765814495919, -2.16, 1.4696938456699071], [-3.741229744348775, 2.16, 0.0], [3.741229744348775, -2.16, 0.0], [1.2470765814495919, 2.16, -1.4696938456699071]], (1, 1, 1): [[0.0, 0.0, 1.8], [-4.072935059634514, 0.0, -0.6], [2.036467529817257, -3.527265229607777, -0.6], [2.036467529817257, 3.527265229607777, -0.6]]}
for name,order,axis,field in jobs:

    cell = glc.unit_cell([0,1,1],[1,0,1],[1,1,0],coordinates="fractional")
    sites = [cell.add_site(p) for p in ([0,0,0],[.5,0,0],[0,.5,0],[0,0,.5])]
    model = glc.model(cell,spin=.5)

    # Cubic axes projected onto each local frame, with the anisotropic g tensor.
    h = 0.6717138156258398*field
    for i,site in enumerate(sites):
        x,y,z = [axis[k-1]*(1 if i in (0,k) else -1)/sqrt(sum(axis)) for k in (1,2,3)]
        projection = [4.32*(-2*x+y+z)/sqrt(6),4.32*(z-y)/sqrt(2),1.80*(x+y+z)/sqrt(3)]
        assert max(abs(u-v) for u,v in zip(projection,frames[tuple(axis)][i])) < 1e-13
        model.set_field(site,[h*q for q in frames[tuple(axis)][i]])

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
