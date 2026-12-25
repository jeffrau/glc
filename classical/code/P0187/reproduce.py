"""Oitmaa, Hamer and Zheng, Series Expansion Methods (Cambridge, 2006), Chapter 2. Ising model.

    H = -J Σ_<ij> σ_i σ_j - h Σ_i σ_i,  σ = ±1
High-temperature series in K = J/kT for ln Z and the susceptibility on the triangular lattice,
Eqs. (2.8), (2.18) and (2.35), and for the susceptibility on the simple cubic lattice, Eq. (2.19).
"""
import json
from math import sqrt
import glc
import glc.experimental as ex

triangular = glc.unit_cell([1, 0], [1/2, sqrt(3)/2])
triangular.add_site([0, 0])
cubic = glc.unit_cell([1, 0, 0], [0, 1, 0], [0, 0, 1])
cubic.add_site([0, 0, 0])

data = {}
# The order counts two powers of 1/T that belong to the field, so the susceptibility reaches
# K⁶ and K¹⁵, as in the book.
for name, cell, order in [("tri", triangular, 8), ("sc", cubic, 17)]:
    model = glc.model(cell, spin=glc.classical_ising())
    model.add_exchange(glc.neighbours(cell), -1)
    calc = ex.renormalized_high_temperature(model, order=order, arithmetic="rational")
    calc.add_observable("σ", glc.spin("z"))
    result = calc.run(threads=8)
    data[name] = {"ln Z": [str(c) for c in result.log_partition().coefficients],
                  "T chi": [str(c) for c in result.susceptibility("σ").coefficients[1:]]}

with open("result.json", "w") as f:
    json.dump(data, f)
