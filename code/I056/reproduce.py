"""Bond susceptibilities in the square Néel state."""
import json
import glc

# A 2×2 repeat carries both the Néel and columnar patterns.
cell = glc.unit_cell([2,0,0],[0,2,0],[0,0,3], dimension=2)
a,b,c,d = [cell.add_site(p) for p in ([0,0],[1,0],[0,1],[1,1])]
axes = [[0,0,1],[0,0,-1],[0,0,-1],[0,0,1]]
data = {}
for ratio in [.05,.1,.15,.2,.25,.275,.3,.325,.35,.375,.4,.425]:
    model = glc.model(cell, spin=0.5)
    model.add_exchange(glc.neighbours(cell),1)
    model.add_exchange(glc.neighbours(cell,shell=2),ratio)
    links = [(a,b,0,1),(b,a,1,-1),(c,d,0,1),(d,c,1,-1)]
    # Frustration and the four-site repeat exceed the default 100,000 clusters.
    calc = glc.ising(model, axes=axes, order=7, algorithm="sites", symmetry=True,
                     limits=dict(max_clusters=4_000_000))
    # Eq. (7) alternates the sign of the source, keeping the exchange uniform.
    bonds = [cell.bond(i, j, [x, 0]) for i, j, x, _ in links]
    tensors = [[[0, 0, 0], [0, 0, 0], [0, 0, w]] for _, _, _, w in links]
    calc.add_static_response(glc.bond_operator(bonds, tensors=tensors))
    data[ratio] = calc.run(threads=8).to_dict()

# Rotate one Néel sublattice about y. Multiply the transverse probe by λt.
# The order-nine energy then contains the order-seven response at degree two in t.
for kind, nodes in {'transverse': [0.0, 0.15, 0.3, 0.45, 0.6, 0.75], 'plaquette': [0.0, 0.05, 0.1, 0.15, 0.2, 0.25]}.items():
    data[kind] = {}
    for t in nodes:
        row = kind == "transverse"
        cell = glc.unit_cell([2,0],[0,1]) if row else glc.unit_cell([1,1],[1,-1])
        a,b = cell.add_site([0,0]),cell.add_site([1,0])
        model = glc.model(cell, spin=.5)
        for i,j,w in [(a,b,1),(b,a,-1)]:
            if row:
                dx = int(w < 0)
                h = 1+w*t
                model.add_exchange(i,j,[dx,0],[[-h,0,0],[0,h,0],[0,0,-1]])
                model.add_exchange(i,i,[0,1],[[-1,0,0],[0,1,0],[0,0,-1]])
                for dy in [1,-1]:
                    model.add_exchange(i,j,[dx,dy],.1)
            else:
                h = .1+w*t
                model.add_exchange(i,i,[1,0],[[h,0,0],[0,h,0],[0,0,.1]])
                model.add_exchange(i,i,[0,1],.1)
        if not row:
            for shift in ([0,0],[-1,-1],[-1,0],[0,-1]):
                model.add_exchange(a,b,shift,[[-1,0,0],[0,1,0],[0,0,-1]])
        calc = glc.ising(model,axes=[[0,0,1],[0,0,1]],order=9,algorithm="sites",
                         symmetry=True,limits=dict(max_clusters=6000000))
        data[kind][t] = calc.run(threads=2).energy.coefficients

with open("result.json", "w") as f:
    json.dump(data,f,allow_nan=False)
