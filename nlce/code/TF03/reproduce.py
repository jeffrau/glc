"""Hamer and Irving, J. Phys. A 17, 1649 (1984), Fig. 1.

Ising model in a transverse field on the triangular lattice, Eq. (2.1),
    H = Σ_i [1 - σ₃(i)] - x Σ_<ij> σ₁(i) σ₁(j) - h Σ_i σ₁(i),
with Pauli matrices σ. The broken curves are numerical linked cluster sums in the ground
state at h = 0. They include every cluster of up to L = 1, 2, 3 or 4 links.
Calculated here: the second derivatives of the energy per site with respect to x and h.
"""
import csv
import json
from math import sqrt
import glc

cell = glc.unit_cell([1, 0], [1/2, sqrt(3)/2])
cell.add_site([0, 0])
links = glc.neighbours(cell)

# Evaluate at the values of x read from the figure.
with open("reference.csv") as f:
    points = sorted({row["x"] for row in csv.DictReader(f)})

data = {}
for x in points:
    # With S = σ/2 the transverse field is 2 and the exchange is -4x.
    model = glc.model(cell, spin=0.5, field=[0, 0, 2])
    model.add_exchange(links, [[-4*float(x), 0, 0], [0, 0, 0], [0, 0, 0]])

    # Any set of connected links is a cluster, even if it leaves out a link between its sites.
    calc = glc.nlce(model, ground_state=True, expansion=glc.bonds(), order=4)
    # For a term -b B in H, the susceptibility of B is -∂²E/∂b².
    calc.add_observable("chi", glc.spin([2, 0, 0]))  # σ₁, which couples to h
    # σ₁(i) σ₁(j) on each link, which couples to x
    calc.add_observable("curvature", glc.bond_operator(links, [[4, 0, 0], [0, 0, 0], [0, 0, 0]]))
    result = calc.run()
    data[x] = {name: [result.susceptibility(name).at_order(L)[0] for L in (1, 2, 3, 4)]
               for name in ("chi", "curvature")}

with open("result.json", "w") as f:
    json.dump(data, f)
