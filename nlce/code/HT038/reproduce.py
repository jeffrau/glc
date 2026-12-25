"""Benton, Jaubert, Singh, Oitmaa and Shannon, Phys. Rev. Lett. 121, 067201 (2018), Fig. 3(b).

Spin-1/2 XXZ model on the pyrochlore lattice, Eq. (1), in local axes,
    H = Σ_<ij> [Jzz Sᶻ_i Sᶻ_j - J± (S⁺_i S⁻_j + S⁻_i S⁺_j)],  Jzz = 1.
Heat capacity per spin of classical spin ice, J± = 0, from a numerical linked cluster expansion
in complete tetrahedra. The largest clusters have five tetrahedra and 16 spins, as in the paper.
The figure shows C against T/T_m, where T_m is the temperature of the maximum.
"""
import csv
import json
import numpy as np
import glc

cell = glc.unit_cell([0, 1/2, 1/2], [1/2, 0, 1/2], [1/2, 1/2, 0], coordinates="fractional")
for position in ([0, 0, 0], [1/2, 0, 0], [0, 1/2, 0], [0, 0, 1/2]):
    cell.add_site(position)
model = glc.model(cell, spin=0.5)
bonds = glc.neighbours(cell)
model.add_exchange(bonds, [[0, 0, 0], [0, 0, 0], [0, 0, 1]])
tetrahedra = glc.simplices(4, bonds=bonds)

def heat_capacity(order, temperatures):
    calc = glc.nlce(model, expansion=tetrahedra, order=order, temperatures=temperatures,
                    arithmetic="double")
    return calc.run(threads=8).heat_capacity()

# For J± = 0 all orders give the same curve (see compare.py), so one tetrahedron gives T_m.
T = np.linspace(0.1, 0.4, 30001).tolist()
T_m = T[np.argmax(heat_capacity(1, T).at_order(1))]

# Evaluate at the values of T/T_m read from the figure.
with open("reference.csv") as f:
    x = [float(row["x"]) for row in csv.DictReader(f)]
C = heat_capacity(5, [T_m*value for value in x])

with open("result.json", "w") as f:
    json.dump({"T_m": T_m, "x": x, "C": {n: C.at_order(n) for n in range(1, 6)}}, f)
