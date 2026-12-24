"""Schäfer et al., Tables III–IV and Figs. 5, 12. Maple-leaf antiferromagnet in units of J."""
import glc, json, numpy as np

# Each cell is the six spins surrounding one vacancy of a triangular lattice.
x = 3**.5 / 2
cell = glc.unit_cell([3*x, -.5], [-x, 2.5], coordinates="cartesian")
for p in ([0, 1], [x, .5], [x, -.5], [0, -1], [-x, -.5], [-x, .5]):
    cell.add_site(p)

model = glc.model(cell, spin=.5)
model.add_exchange(glc.neighbours(cell), 1)

# An order counts occupied hexagons. Keep all bonds between them.
calc = glc.nlce(model, expansion=glc.cells(), order=3, ground_state=True)
r = calc.run(threads=2)
energies = [r.energy.at_order(n)[0] for n in range(1, r.order + 1)]

# Ground-state correlations for each graph of Fig. 12.
with open('bonds.json') as f:
    clusters=json.load(f)
corr, other = {}, {}
for key, edges in clusters.items():
    m=glc.model()
    s=[m.add_spin(.5) for _ in range(1+max(max(e) for e in edges))]
    for i,j in edges:
        m.add_exchange(s[i],s[j],[0],1)
    c=glc.nlce(m, expansion=glc.cells(), order=1, ground_state=True)
    c.add_static_structure_factor({"z":glc.spin("z")})
    r=c.run(threads=1)
    corr[key]=[3*r.connected_correlation(i,j,per="cell").at_order(1)[0].real for i,j in edges]
    other[key] = [3*r.connected_correlation(i,j,per="cell").at_order(1)[0].real
                  for i in range(len(s)) for j in range(i+1,len(s)) if [i,j] not in edges]

# Use the thermal limit on degenerate triangles. One cell is a whole support.
with open("triangles.json") as f:
    graphs = json.load(f)
tri = {}
for key, g in graphs.items():
    m = glc.model()
    s = [m.add_spin(.5) for _ in range(g["order"]+2)]
    for i,j in g["edges"]:
        m.add_exchange(s[i],s[j],[0],1.)
    c = glc.nlce(m, expansion=glc.cells(), order=1, temperatures=[1e-12,1e-18], arithmetic="double")
    a,b = c.run(threads=1).energy_per_cell.at_order(1)
    assert abs(a-b) < 1e-12
    tri[key] = b

# Finite-temperature structure factors for Fig. 5(a–c).

with open("momentum.json") as f:
    grid = json.load(f)
t = 3**.5 / 2
positions = [(0,1),(t,.5),(t,-.5),(0,-1),(-t,-.5),(-t,.5)]
m = glc.model()
s = [m.add_spin(.5) for _ in positions]
for i in range(6):
    m.add_exchange(s[i-1],s[i],[0],1.)
c = glc.nlce(m, expansion=glc.cells(), order=1, temperatures=grid["T"], arithmetic="double")
c.add_static_structure_factor({"z": glc.spin("z")})
r = c.run(threads=1)
maps = {}
for k,(name,spec) in enumerate(grid["panels"].items()):
    x,y = np.meshgrid(spec["x"]["centres"],spec["y"]["centres"])
    # Isotropy turns the dot product in Eq. (15) into three times zz.
    S = np.zeros_like(x)
    for i,(a,b) in enumerate(positions):
        for j,(u,v) in enumerate(positions):
            zz = r.connected_correlation(i,j,per="cell").at_order(1)[k].real
            S += (4/6)*zz*np.cos(np.pi*((u-a)*x + (v-b)*y))
    maps[name] = dict(spec=spec, kind="glc", method="Fourier sum of all 36 ordered GLC spin pairs on an isolated hexagon, Eq. (15).", values=S.tolist(), mask=[[""]*len(x[0])]*len(y))

with open("result.json","w") as f:
    json.dump(dict(hex=energies, nn=corr, other=other, tri=tri, maps=maps), f, allow_nan=False)
