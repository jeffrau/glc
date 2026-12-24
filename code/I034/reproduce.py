"""Spin-half triangular and kagome expansions in the local 120-degree frames."""
import glc
import json
from math import sqrt

data = {}
for lattice in ("tri","kag"):
    cell = glc.unit_cell([1,0],[.5,sqrt(3)/2],coordinates="fractional")
    cell.add_site([0,0])
    if lattice=="kag":
        cell.add_site([.5,0])
        cell.add_site([0,.5])
    m = glc.model(cell,spin=.5)
    # Eq. (2) uses Pauli spins. Direct the three positive steps A→B→C→A.
    j = [[-2,0,-2*sqrt(3)],[0,4,0],[2*sqrt(3),0,-2]]
    if lattice=="tri":
        a = cell.sites[0]
        for step in ([1,0],[0,-1],[-1,1]):
            m.add_exchange(a,a,step,j)
    else:
        a,b,c = cell.sites
        m.add_exchange(a,b,[0,0],j)
        m.add_exchange(b,c,[0,0],j)
        m.add_exchange(c,a,[0,0],j)
        m.add_exchange(b,a,[1,0],j)
        m.add_exchange(c,b,[-1,1],j)
        m.add_exchange(a,c,[0,-1],j)
    z = glc.spin([0,0,2])
    opts = dict(axes=[[0,0,1]]*len(cell.sites), algorithm="sites", symmetry=True,
                limits=dict(max_clusters=6_000_000))
    bulk, corr = (11,9) if lattice=="tri" else (10,10)
    calc = glc.ising(m, order=bulk, **opts)
    calc.add_observable("M",z)
    r = calc.run(threads=6)
    calc = glc.ising(m, order=corr, **opts)
    calc.add_static_structure_factor({"z":z})
    s = calc.run(threads=6).variance("z",momentum=[0,0])
    data[lattice] = [r.energy.coefficients,r.expectation("M").coefficients,s.coefficients]

with open("result.json", "w") as f:
    json.dump(data, f, allow_nan=False)
