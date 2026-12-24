"""Ising model and O(2) and O(3) rotors in Tables 1–3."""
import numpy as np
import glc
import json
from math import sqrt

data = {}
for name,vector,n in [("square",[0,1],9),("tri",[.5,sqrt(3)/2],8)]:
    cell = glc.unit_cell([1,0],vector)
    cell.add_site([0,0])
    # Each Pauli matrix contributes a factor of two in spin notation.
    m = glc.model(cell,spin=.5,field=[0,0,2])
    m.add_exchange(glc.neighbours(cell),[[-4,0,0],[0,0,0],[0,0,0]])
    spec = dict(order=n,axes=[[0,0,1]],algorithm="sites",symmetry=True)
    g = glc.ising(m,arithmetic="rational",**spec)  # Check the last printed digits exactly.
    g.add_excitations()
    r = g.run(threads=1)
    x = glc.ising(m,**spec)
    x.add_static_response(glc.spin([2,0,0]))  # Ordering field, transverse to the reference axis
    data[name] = [r.energy.coefficients_text,r.band_series([0,0]).coefficients_text,
                  x.run(threads=1).static_response().susceptibility.coefficients]

def rotor(d, cutoff):
    # Each site insertion changes angular momentum by one unit.
    if d == 2:
        j = np.arange(-cutoff, cutoff+1)
        up = np.diag(np.ones(2*cutoff), -1)
        return np.diag(j**2), {"x":(up + up.T)/2, "y":(up - up.T)/(2j)}
    levels = [(j,m) for j in range(cutoff+1) for m in range(-j,j+1)]
    h = np.diag([j*(j+1) for j,m in levels])
    z = np.zeros_like(h, dtype=float)
    up = np.zeros_like(z)
    # Multiplication by cos(theta) and sin(theta) exp(i phi) in spherical harmonics.
    for i,(j,m) in enumerate(levels):
        if j == cutoff:
            continue
        den = (2*j+1)*(2*j+3)
        z[levels.index((j+1,m)), i] = sqrt(((j+1)**2-m*m)/den)
        up[levels.index((j+1,m+1)), i] = -sqrt((j+m+1)*(j+m+2)/den)
        up[i, levels.index((j+1,m-1))] = sqrt((j-m+1)*(j-m+2)/den)
    return h, {"x":(up+up.T)/2, "y":(up-up.T)/(2j), "z":z+z.T}

vectors = {"line":([1],), "square":([1,0],[0,1]), "tri":([1,0],[.5,sqrt(3)/2])}
# A return path of n bonds visits at most j=n//2 locally.
# Allow one extra level for the first multiplet or two field insertions.
cases = [
    (2, 'line', 'gap', 8),
    (2, 'line', 'chi', 8),
    (2, 'square', 'gap', 7),
    (2, 'square', 'chi', 7),
    (2, 'square', 'energy', 8),
    (2, 'tri', 'gap', 6),
    (2, 'tri', 'chi', 6),
    (2, 'tri', 'energy', 8),
    (3, 'line', 'gap', 6),
    (3, 'line', 'chi', 6),
    (3, 'square', 'gap', 6),
    (3, 'square', 'chi', 6),
    (3, 'tri', 'gap', 5),
    (3, 'tri', 'chi', 5),
]
for d, name, kind, order in cases:
    model = glc.model(glc.unit_cell(*vectors[name]))
    h, ops = rotor(d, order//2 + int(kind != "energy"))
    a = model.add_local(h, ops)
    for op in ops:
        model.add_product(glc.neighbours(model.cell), op, op, -1)
    c = glc.local_product(model, order=order, algorithm="abstract_graphs")
    if kind == "gap":
        c.add_excitations()
        result = c.run(threads=1)
        bands = result.branches([0,0,0])
        assert len(bands) == 1 and bands[0]["multiplicity"] == d
        data[f"{d}_{name}_gap"] = [b["energy"] for b in bands]
    elif kind == "chi":
        c.add_static_response(glc.operator(a, "x"), method="direct")
        result = c.run(threads=1)
        data[f"{d}_{name}_chi"] = result.static_response(per="cell").susceptibility.coefficients
    else:
        result = c.run(threads=1)
    data[f"{d}_{name}_E_{kind}"] = result.energy_per_cell.coefficients
with open("result.json", "w") as f:
    json.dump(data, f, allow_nan=False)
