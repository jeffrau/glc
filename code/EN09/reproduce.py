"""Devakul and Singh, Figs. 2–3. Entropy per unit area of a cubic Ising interface."""
import json
import glc
import glc.experimental as ex

cell = glc.unit_cell([1,0,0], [0,1,0], [0,0,1])
cell.add_site([0,0,0])
m = glc.model(cell, spin=.5, field=[2,0,0])  # Pauli σ = 2S, h = J = 1.
m.add_exchange(glc.neighbours(cell), [[0,0,0], [0,0,0], [0,0,-4]])

high = glc.high_field(m, order=8)  # J/h
low = glc.ising(m, axes=[[0,0,1]], order=14)  # h/J on the +z branch
data = {}
for phase, calc in [("high", high), ("low", low)]:
    # Cut between adjacent xy layers. The three indices label the plotted curves.
    r = ex.renyi_entropy(calc, planes=[([0,0,1], .5)], indices=[2,6,10], threads=4)
    data[phase] = {n: r.series(n).coefficients for n in (2,6,10)}

with open("result.json", "w") as f:
    json.dump(data, f, indent=2, allow_nan=False)
