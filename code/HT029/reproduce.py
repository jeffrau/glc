"""Kagome exchange polynomials of the spin-half Heisenberg model, Eq. (24)."""
import json
from math import sqrt
import glc

cell = glc.unit_cell([1,0], [.5,sqrt(3)/2], coordinates="fractional")
for p in ([0,0], [.5,0], [0,.5]):
    cell.add_site(p)
# The three third-neighbour bonds per cell cross hexagons.
diagonal, = [c.members for c in glc.neighbour_classes(cell,3) if len(c.members) == 3]
bonds = {"1": glc.neighbours(cell), "2": glc.neighbours(cell,2), "d": diagonal}

def thermal(couplings, order, h=None):
    m = glc.model(cell, spin=.5, field=[0,0,h or 0])
    for shell, j in couplings.items():
        if j:
            m.add_exchange(bonds[shell], 2*j)
    calc = glc.high_temperature(m, order=order, field_order=4 if h is None else 2,
                                arithmetic="rational", symmetry=True, limits=dict(max_clusters=8_000_000))
    if h is None:
        calc.add_observable("z", glc.spin("z"))
    r = calc.run(threads=5)
    z = r.log_partition().coefficients
    if h is not None:
        return z
    return [z, r.field_derivative("z",2).coefficients, r.field_derivative("z",4).coefficients]

# Lower set in J₂, Jd, h² at J₁ = 1. Higher orders on two- and one-exchange cuts.
data = {"kagome": {}, "mixed": {}}
for i in range(9):
    for j in range(9-i):
        for k in range((8-i-j)//2+1):
            data["kagome"][f"{i}_{j}_{k}"] = thermal({"1":1,"2":i,"d":j},8,k)
for pair in ("12","1d","2d"):
    directions = [(1,0),(0,1),(1,1),(1,-1),(2,1),(2,-1)]
    if "d" in pair:
        directions += [(1,2),(1,-2),(3,1),(3,-1)]
    for a,b in directions:
        data["mixed"][f"{pair},{a},{b}"] = thermal(dict(zip(pair,(a,b))),9)
data["axes"] = {s: thermal({s:1},12) for s in "12"}
data["diagonal"] = [thermal({"d":1},13,h) for h in range(7)]

with open("result.json", "w") as f:
    json.dump(data, f, default=str, allow_nan=False)
