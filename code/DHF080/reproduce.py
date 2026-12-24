"""Gordon and Kee, Eqs. (7)–(8). Integer-spin Kitaev chain with K0 = 1, K1 = λ."""
import json
from math import sqrt
import glc

# Swap x and z in Eq. (7). W0 = (−1)^(mA+mB) is conserved on each dimer.
def dimer(s, parity):
    m = range(-s, s+1)
    states = [(a,b) for a in m for b in m if (-1)**(a+b) == parity]

    def sx(i, j):
        return sqrt(s*(s+1) - i*j)/2 if abs(i-j) == 1 else 0

    h0 = [[sx(a,c)*sx(b,d) for c,d in states] for a,b in states]
    z = {side: [[u[i] if u == v else 0 for v in states] for u in states]
         for i,side in enumerate("AB")}
    return glc.local_space(h0, z, physical_spins=2)

# Use two dimers per cell to compare uniform and alternating W0 sectors.
data = {}
for spin, order in [(1,6), (2,8)]:
    for name, left, right in [("plus",1,1), ("minus",-1,-1), ("alternating",1,-1)]:
        cell = glc.unit_cell([2], coordinates="cartesian")
        a, b = cell.add_site([0]), cell.add_site([1])
        model = glc.model(cell, sites={a:dimer(spin,left), b:dimer(spin,right)})
        model.add_product(a, "B", b, "A", [0])  # Weak Sz Sz links within and between cells.
        model.add_product(b, "B", a, "A", [1])
        result = glc.local_product(model, order=order).run(threads=2)
        data[f"{spin}_{name}"] = [e/2 for e in result.energy_per_cell.coefficients]  # Per dimer.

with open("result.json", "w") as f:
    json.dump(data, f, allow_nan=False)
