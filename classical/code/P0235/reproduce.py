"""Butera and Comi, Phys. Rev. B 56, 8212 (1997), Appendices A–D.

N-vector model (unit vectors with N components) on the simple cubic and bcc lattices, Eq. (2),
    H = -(1/2) Σ_<x,x'> v(x)·v(x').
The first coefficients of the printed series, such as 6/N for the susceptibility on the simple cubic lattice,
show that the sum counts each bond twice. A bond then has energy -v(x)·v(x').
Series in β = 1/kT for the susceptibility and the second moment of the spin correlations. The
paper gives them for any N. They are calculated here for N = 1, 2 and 3.
"""
import json
from math import cos, pi, sin
import numpy as np
import glc
import glc.experimental as ex

vectors = {"sc": [[1, 0, 0], [0, 1, 0], [0, 0, 1]], "bcc": [[-1, 1, 1], [1, -1, 1], [1, 1, -1]]}
# One of each pair ±d of neighbour vectors, in units of the lattice vectors.
neighbours = {"sc": [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
              "bcc": [[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 1]]}
# Last power of β reached for the susceptibility. The paper goes to β²¹.
last = {("sc", 1): 21, ("sc", 2): 20, ("sc", 3): 17, ("bcc", 1): 21, ("bcc", 2): 19, ("bcc", 3): 17}

data = {}
for (lattice, N), power in last.items():
    cell = glc.unit_cell(*vectors[lattice])
    site = cell.add_site([0, 0, 0])
    bonds = glc.neighbours(cell)
    component = "z" if N == 1 else "x"  # GLC calls the only component of v for N = 1 "z".

    # Uniform susceptibility. The order counts two powers of β that belong to the field.
    # The highest orders have more clusters than the default limit of 100,000.
    model = glc.model(cell, spin=glc.classical_spin(N))
    model.add_exchange(bonds, -1)
    calc = ex.renormalized_high_temperature(model, order=power + 2, arithmetic="rational",
                                            limits={"max_clusters": 2_000_000})
    calc.add_observable("v", glc.spin(component))
    chi = calc.run(threads=8).susceptibility("v").coefficients
    data[lattice + str(N)] = {"T chi": [str(c) for c in chi[1:]]}

    if N == 1:
        # Correlations <Sᶻ(0) Sᶻ(x)> for every x through order 10, for H = -Σ Sᶻ(x) Sᶻ(x') with
        # each bond counted once and Sᶻ = v/2. In this form GLC has exact arithmetic for them.
        model = glc.model(cell, spin=1/2)
        model.add_exchange(bonds, [[0, 0, 0], [0, 0, 0], [0, 0, -1]])
        calc = glc.high_temperature(model, order=10, algorithm="abstract_graphs", arithmetic="rational",
                                    limits={"max_clusters": 4_000_000})
        calc.add_static_structure_factor({"Sz": glc.spin("z")})
        pairs = calc.run(threads=8).connected_correlations("Sz", "Sz")
        data[lattice + str(N)]["correlations"] = [[r, [str(c) for c in series]]
                                                  for r, series in pairs.items()]
        continue

    # Susceptibility χ(q) to a field that turns in the xy plane by the angle q per unit length along x.
    # In a frame that turns with it the field is uniform, and a bond with step dx along x becomes
    #     -v(x)·R(q dx) v(x'),
    # where R rotates about z. The angles are q = πj/9 with j = 0 to 9, through β⁹.
    chi_q = []
    for j in range(10):
        model = glc.model(cell, spin=glc.classical_spin(N))
        for step in neighbours[lattice]:
            dx = np.dot(step, vectors[lattice])[0]
            c, s = cos(pi*j*dx/9), sin(pi*j*dx/9)
            model.add_exchange(site, site, step, [[-c, s, 0], [-s, -c, 0], [0, 0, -1]])
        calc = ex.renormalized_high_temperature(model, order=11)
        calc.add_observable("v", glc.spin("x"))
        chi_q.append(list(calc.run().susceptibility("v").coefficients[1:]))
    data[lattice + str(N)]["T chi(q)"] = chi_q

with open("result.json", "w") as f:
    json.dump(data, f)
