"""Oitmaa, Hamer and Zheng, Series Expansion Methods (Cambridge, 2006), Chapter 3.

Ferromagnet of classical unit vectors, Eq. (3.1):
    H = -J Σ_<ij> µ_i·µ_j,  J > 0.
Plane rotators (two components) on the square and simple cubic lattices, Table 3.8, and the
Ising model on the triangular lattice, Eqs. (3.23) and (3.32).

GLC gives series in K = J/T per site: T times the susceptibility for a field along one direction,
and log Z. For the vertex functions of Table 3.6 it gives log Z of a single rotator in a field h, in
powers of h/T. compare.py turns these series into the book's numbers.
"""
import json
import glc
import glc.experimental as ex

# The order counts two powers of 1/T that belong to the field. So order 14 gives the
# susceptibility through K¹², the last row of Table 3.8.
runs = [("sq_rot", [[1, 0], [0, 1]], glc.classical_planar(), 14),
        ("sc_rot", [[1, 0, 0], [0, 1, 0], [0, 0, 1]], glc.classical_planar(), 14),
        ("tri", [[1, 0], [0.5, 3**0.5/2]], glc.classical_ising(), 6)]
data = {}
for name, basis, spin, order in runs:
    cell = glc.unit_cell(*basis)
    cell.add_site([0]*len(basis))
    model = glc.model(cell, spin=spin)
    model.add_exchange(glc.neighbours(cell), -1)

    # Vertex-renormalized expansion. Its series are those of glc.high_temperature.
    calc = ex.renormalized_high_temperature(model, order=order, arithmetic="rational")
    calc.add_observable("µ", glc.spin("z" if name == "tri" else "x"))
    result = calc.run()
    data[name] = {"chi": [str(c) for c in result.susceptibility("µ").coefficients[1:]],
                  "logz": [str(c) for c in result.log_partition().coefficients]}

# One rotator, H = -h µ_x with h = 1. Its log Z through (h/T)⁸ gives the bare vertices up to M8.
model = glc.model()
model.add_spin(glc.classical_planar(), field=[1, 0, 0])
result = glc.high_temperature(model, order=8, arithmetic="rational").run()
data["single spin"] = [str(c) for c in result.log_partition().coefficients]

with open("result.json", "w") as f:
    json.dump(data, f)
