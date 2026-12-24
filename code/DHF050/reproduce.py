"""Minakawa, Nasu and Koga. Set Jy = 0, Jz = 1 and Jx = λ."""
import json
from math import sqrt
import glc

# Eq. (5). A π rotation of both integer spins around x reverses both z projections.
def dimer(s, parity):
    m = range(-s, s+1)
    states = [(a,b) for a in m for b in m if (a,b) > (0,0)]
    if parity == 1:
        states.append((0,0))  # The fixed state is even.

    def sx(i, j):
        return sqrt(s*(s+1) - i*j)/2 if abs(i-j) == 1 else 0

    # Use the normalized combinations of |a,b> and parity times |−a,−b>.
    def element(u, v, i):
        a, b = u[i], u[1-i]
        c, d = v[i], v[1-i]
        norm = sqrt((1+(u==(0,0)))*(1+(v==(0,0))))
        return (sx(a,c)*(b==d) + parity*sx(a,-c)*(b==-d))/norm

    h0 = [[-a*b if (a,b)==v else 0 for v in states] for a,b in states]
    x = {side: [[element(u,v,i) for v in states] for u in states]
         for i,side in enumerate("AB")}
    return glc.local_space(h0, x, physical_spins=2)

data = {}
for spin in (1, 2, 3):
    # Without y bonds the honeycomb is a set of independent x-z chains.
    for name, parity in [("plus",1), ("minus",-1)]:
        cell = glc.unit_cell([1])
        site = cell.add_site([0])
        model = glc.model(cell, sites={site:dimer(spin,parity)})
        model.add_product(site, "B", site, "A", [1], -1)
        # The first splitting of the uniform sectors occurs at order 4S.
        result = glc.local_product(model, order=4*spin).run(threads=3)
        data[f"{spin}_{name}"] = result.energy_per_cell.coefficients

with open("result.json", "w") as f:
    json.dump(data, f, allow_nan=False)
