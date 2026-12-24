"""Triangular hard-core bosons, preprint Tables I and III."""
import json
from math import sqrt
import glc

data = {}
axes = [[0,0,1], [0,0,1], [0,0,-1]]
limits = dict(max_clusters=8_000_000, kernel_cache_bytes=2*1024**3)
steps = [[0,0], [-1,0], [-1,-1]]
zz = [[0,0,0], [0,0,0], [0,0,1]]
# Two thirds. The uniform field selects the up-up-down state.
cell = glc.unit_cell([1.5,-sqrt(3)/2,0], [0,sqrt(3),0], [0,0,3], dimension=2, coordinates="fractional")
a, b, c = [cell.add_site(x) for x in [[0,0], [2/3,1/3], [4/3,2/3]]]
model = glc.model(cell, spin=.5, field=[0,0,1.5])
model.add_exchange(glc.neighbours(cell), 1)
for name, n, op in [("m", 12, glc.spin("z", weights=[1.5,1.5,-3])),
                    ("pair", 11, glc.bond_operator([cell.bond(a,b,s) for s in steps], zz))]:
    calc = glc.ising(model, order=n, axes=axes, algorithm="sites", symmetry=True, limits=limits)
    calc.add_observable(name, op)
    data["bosons_"+name] = calc.run().to_dict()

# Choose a unit reciprocal coordinate for the three-sublattice density wave.
cell = glc.unit_cell([1,0], [0,1])
a, b, c = [cell.add_site(x) for x in [[0,0], [2/3,1/3], [4/3,2/3]]]
model = glc.model(cell, spin=.5, field=[0,0,1.5])
for x, y, shifts in [(a,b,steps), (b,c,steps), (c,a,[[2,1],[1,1],[1,0]])]:
    for shift in shifts:
        model.add_exchange(x, y, shift, 1)
calc = glc.ising(model, order=10, axes=axes, algorithm="sites", limits=limits)
calc.add_static_structure_factor({"S0": glc.spin("z")}, momenta=[[0],[1]])
data["bosons_structure_S_sites"] = calc.run(threads=14).to_dict()

# Half filling. Rotate alternate rows about x for t = .06. The stripe wavevector becomes zero.
cell = glc.unit_cell([1,0], [.5,sqrt(3)/2])
a = cell.add_site([0,0])
options = dict(axes=[[0,0,1]], algorithm="sites", symmetry=True,
               limits=dict(max_clusters=15_000_000, kernel_cache_bytes=2**29))
def stripe(h):
    model = glc.model(cell, spin=.5, field=[0,0,h])
    for shift, s in [([1,0],1), ([0,1],-1), ([-1,1],-1)]:
        model.add_exchange(a,a,shift,[[-.12,0,0], [0,-.12*s,0], [0,0,s]])
    return model

for name, n, op in [("stripe",11,glc.spin("z")), ("aa",10,glc.bond_operator([cell.bond(a,a,[1,0])],zz))]:
    calc = glc.ising(stripe(0), order=n, auxiliary_field=.25, **options)
    calc.add_observable(name, op)
    data[name] = calc.run(threads=2).to_dict()

# For the connected variance interpolate fixed fields to implement h(λ)=(1−λ)/4.
data["grid"] = {}
for j in range(-6,7):
    n = [9,9,9,8,8,7,6][abs(j)]
    calc = glc.ising(stripe(.25+j/4096), order=n, arithmetic="quad", **options)
    calc.add_static_structure_factor({"sz":glc.spin("z")}, momenta=[[0,0]])
    series = calc.run(threads=2).to_decimal_dict()["series"]
    data["grid"][str(j)] = list(map(str, series["static_structure_q0_probe0"]["coefficients"]))
# Only the value of a₁₀(h) enters at order ten, so it needs no numerical derivative.
calc = glc.ising(stripe(.25), order=10, **options)
calc.add_static_structure_factor({"sz":glc.spin("z")}, momenta=[[0,0]])
series = calc.run(threads=2).to_dict()["series"]
data["grid"]["0"].append(str(series["static_structure_q0_probe0"]["coefficients"][10]))

with open("result.json", "w") as f:
    json.dump(data, f, allow_nan=False)
