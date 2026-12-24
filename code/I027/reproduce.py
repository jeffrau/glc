import json
import glc
from math import sqrt
hc = glc.unit_cell([1,0],[.5,sqrt(3)/2],coordinates="fractional")
hc.add_site([0,0])
hc.add_site([1/3,1/3])
tri = glc.unit_cell([1,0],[.5,sqrt(3)/2])
tri.add_site([0,0])

# Model, lattice, spin, XY, energy and moment order, gap order, field orders
models = [
    ("half",hc,0.5,False,14,10,{'parallel': 12, 'perpendicular': 12}),
    ("one",hc,1,False,12,10,{'parallel': 10, 'perpendicular': 10}),
    ("xy",hc,0.5,True,14,10,{'xx': 12, 'yy': 12, 'zz': 12}),
    ("tri",tri,0.5,True,11,9,{'xx': 10, 'yy': 10, 'zz': 10}),
]
axis = {"parallel":"z","perpendicular":"x","xx":"z","yy":"x","zz":"y"}
data = {}
for name,cell,spin,xy,ground,gap,fields in models:
    m = glc.model(cell,spin=spin)
    # Rotate the B sublattice by π about x. The staggered field becomes uniform.
    J = [[1,0,0],[0,-1,0],[0,0,-1]] 
    # For XY relabel the physical x,y,z components as z,x,y.
    if xy:
        J = [[-1,0,0],[0,0,0],[0,0,-1]]
    m.add_exchange(glc.neighbours(cell),J)
    axes = [[0,0,1]]*2 if cell is hc else [[0,0,1]]
    def series(n):
        return glc.ising(m,axes=axes,order=n,algorithm="sites",symmetry=True,limits={"max_clusters":2_000_000})
    row = data[name] = {}
    c = series(ground)
    c.add_observable("M",glc.spin("z"))
    r = c.run(threads=4)
    row["energy"] = r.energy.coefficients
    row["moment"] = r.expectation("M").coefficients
    for key,n in fields.items():
        c = series(n)
        c.add_static_response(glc.spin(axis[key]))
        row[key] = c.run(threads=4).static_response().susceptibility.coefficients
    c = series(gap)
    c.add_excitations()
    r = c.run(threads=4)
    # For the two XY branches at Γ take the one with the lower linear slope.
    row["gap"] = min(r.branches([0,0]),key=lambda b:b["energy"][1])["energy"]
with open("result.json","w") as f:
    json.dump(data,f,allow_nan=False)
