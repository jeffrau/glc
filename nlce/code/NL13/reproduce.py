"""Smith et al., Phys. Rev. X 15, 021033. Table I and Fig. 9.

For each nearest-neighbor bond of the pyrochlore,
H_ij = Jx Sx_i Sx_j + Jy Sy_i Sy_j + Jz Sz_i Sz_j in the rotated local axes.
Bare linked expansion through six complete tetrahedra. Zero field, spin 1/2.
"""
import json
from itertools import combinations
from collections import defaultdict

import glc
import numpy as np

# Exchange energies in meV and rotation angle in units of π.
models = {
    "a": (0,     .0414,  .0026,  0),
    "b": (.045, -.001,  -.012,   .22),
    "c": (.0167, .044,   .0103,  .1074),
    "d": (.0252, .047,   .0078, -.1844),
    "e": (.046,  .022,   .011,  -.0091),
    "f": (.0635, .0635,  .011,   0),
}
T = [.2, .3, .8, 2.5, 5.]
kB = .08617333262145178  # meV/K
# Positions are in quarters of the conventional cubic cell.
positions = np.array([[0,0,0],[0,1,1],[1,0,1],[1,1,0]])
primitive = 2*positions[1:]
shifts = np.array([[0,0,0], [-1,0,0], [0,-1,0], [0,0,-1]])

def calculation(Jx, Jy, Jz):
    cell = glc.unit_cell(*primitive.tolist(), coordinates="cartesian")
    model = glc.model(cell)
    sites = [model.add_spin(.5, r) for r in positions.tolist()]
    neighbors = [s.at(d) for s,d in zip(sites, shifts.tolist())]
    J = np.diag([Jx,Jy,Jz]).tolist()
    for i,j in combinations(range(4),2):
        model.add_exchange(sites[i], sites[j], [0,0,0], J)
        model.add_exchange(sites[i], sites[j], (shifts[j]-shifts[i]).tolist(), J)
    c = glc.nlce(model, expansion=glc.units([sites,neighbors]), order=6,
                 temperatures=[kB*t for t in T], arithmetic="double",
                 limits=dict(nlce_plan_sectors=True, nlce_sector_streaming=True))
    # When Jx = Jy a spin rotation makes the two transverse responses equal.
    axes = "xz" if Jx == Jy else "xyz"
    c.add_static_structure_factor({"S"+a: glc.spin(a) for a in axes})
    return c

def correlations(r, axial):
    # π rotations about each local spin axis make mixed components zero.
    # The same-axis correlator is real. Both directions enter the sum.
    C = defaultdict(lambda: np.zeros((3,len(T))))
    for order in r["increments"]:
        for row in order:
            if row["quantity"] != "covariance":
                continue
            a,i = divmod(row["a"],4)
            b,j = divmod(row["b"],4)
            if a != b:
                continue
            d = positions[j]-positions[i] + row["delta"] @ primitive
            axis = 2*a if axial else a
            # Native rows are per primitive cell, which has four spins.
            C[i,j,tuple(d)][axis] += np.array(row["values"])[:,0]/4
    rows = []
    for (i,j,d), values in C.items():
        if axial:
            values[1] = values[0]
        rows.append([i, j, list(map(int,d)), values.tolist()])
    return rows

results = {}
for panel,(Jx,Jy,Jz,theta) in models.items():
    print("Figure 9", panel, flush=True)
    r = calculation(Jx,Jy,Jz).run(threads=1)
    results[panel] = dict(theta_pi=theta, order=r["computed_order"],
                          T=T, pairs=correlations(r,Jx==Jy))
    with open("result.json","w") as f:
        json.dump(results,f)
