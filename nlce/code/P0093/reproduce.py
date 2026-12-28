"""Ce2Sn2O7, Eq. (2) and Fig. 4(c). Bare sixth-order HHL scattering at zero field."""
import json
from itertools import combinations
import numpy as np
import glc

cell = glc.unit_cell([0, 2, 2], [2, 0, 2], [2, 2, 0], coordinates="fractional")
sites = [cell.add_site(x) for x in ([0, 0, 0], [.5, 0, 0], [0, .5, 0], [0, 0, .5])]
model = glc.model(cell, spin=.5)
shifts = [[[0, 0, 0]]*4, [[0, 0, 0], [-1, 0, 0], [0, -1, 0], [0, 0, -1]]]
units = [[s.at(d) for s, d in zip(sites, tetra)] for tetra in shifts]
for i, j in combinations(range(4), 2):
    for tetra in shifts:
        bond = cell.bond(sites[i], sites[j], np.subtract(tetra[j], tetra[i]).tolist())
        model.add_exchange(bond, np.diag([.045, -.001, -.012]).tolist())  # meV
T = [.2, .3, .8, 2.5, 5, 12]
calc = glc.nlce(model, expansion=glc.units(units), order=6,
                temperatures=[.08617333262145178*t for t in T], arithmetic="double",
                limits=dict(nlce_plan_sectors=True, nlce_sector_streaming=True,
                            max_local_workspace_bytes=24 * 1024**3))
calc.add_static_structure_factor({"S"+d: glc.spin(d) for d in "xyz"})
result = calc.run(threads=1).to_dict()

# Only the grid and labels come from the panel. Positions are in quarter cells.
with open("map-fig4c.json") as f:
    spec = json.load(f)["spec"]
spec["order"] = {"tetrahedra": result["computed_order"]}
grid = np.meshgrid(spec["x"]["centres"], spec["y"]["centres"])
H, L = [x.ravel() for x in grid]
pos = np.array([[0, 0, 0], [0, 1, 1], [1, 0, 1], [1, 1, 0]])
C = np.zeros((3, len(H), 4, 4))
for order in result["increments"]:
    for p in order:
        if p["quantity"] != "covariance":
            continue
        a, i = divmod(p["a"], 4)
        b, j = divmod(p["b"], 4)
        if a != b:  # Mixed XYZ correlations vanish by spin rotation symmetry.
            continue
        x, y, z = pos[j] - pos[i] + p["delta"] @ (2*pos[1:])
        v = np.array(p["values"])[:, 0] / 4  # per spin
        C[a, :, i, j] += np.cos(np.pi/2*((x+y)*H + z*L)) * (np.where(H < 0, v[2], v[1]) - v[5])

# Placke, Appendix D, Eqs. D.12–17. Rotate both site amplitudes by 0.19 pi.
ez = (1 - 2*pos)/np.sqrt(3)
ex, ey = ez*[-1, -1, 2]/np.sqrt(2), ez*[1, -1, 0]*np.sqrt(1.5)
q = np.column_stack([H, H, L])
unit = q / np.linalg.norm(q, axis=1)[:, None]
P = np.eye(3) - unit[:, :, None]*unit[:, None, :]
s, c = np.sin(.19*np.pi), np.cos(.19*np.pi)
maps = {}
for key, scale in [("physical", 1), ("fig4c", .25)]:  # Trial reduction affects only the form factor.
    k = q*(scale*2*np.pi/10.6516*2*.529177210903/17)
    t = (k*k).sum(1)[:, None, None]
    u, v, w = [(k @ e.T)[:, :, None] for e in (ex, ey, ez)]
    f1 = (35 + 364*t - 3760*t**2 + 2880*t**3)/(35*(1+4*t)**8)
    f3 = (9 + 200*t - 240*t**2)/(9*(1+4*t)**8)
    dx = (36/7)*f3*((u*u-v*v)*ex - 2*u*v*ey)
    dy = -(36/7)*f3*(2*u*v*ex + (u*u-v*v)*ey)
    dz = (9/7)*f1*ez + (18/5)*f3*((t-3*w*w)*ez - 2*w*(u*ex+v*ey))
    amplitudes = [c*dx+s*dz, dy, c*dz-s*dx]
    intensity = 16*sum(np.einsum("nik,nkl,njl,nij->n", d, P, d, corr, optimize=True)
                       for d, corr in zip(amplitudes, C))
    maps[key] = intensity.reshape(grid[0].shape).tolist()

panel = dict(spec=spec, kind="glc", values=maps["fig4c"], mask=np.full(grid[0].shape, "").tolist(),
             method="Bare six-tetrahedron sum. Transverse dipole and octupole scattering, with a trial factor of 1/4 in the form factor momentum only.")
with open("result.json", "w") as f:
    json.dump(dict(maps={"fig4c": panel}, physical=maps["physical"]), f, allow_nan=False)
