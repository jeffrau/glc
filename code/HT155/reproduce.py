"""Stephenson, Pirnie, Wood and Eve, Phys. Lett. A 27, 2 (1968). Heisenberg ferromagnet.

    H = -2J Σ_<ij> S_i·S_j,  J = 1,  spin 1/2 and 1,
on the fcc, bcc, simple cubic, triangular and square lattices. The letter does not write H out.
This is Eq. (1) of its ref. 1, Rushbrooke and Wood, Mol. Phys. 1, 257 (1958). Susceptibility and
heat capacity per spin through (J/kT)⁸, for the coefficients a_7 and C_6 on p. 3.
"""
import json
from math import sqrt
import glc

lattices = {
    "square": [[1, 0], [0, 1]],
    "tri": [[1, 0], [1/2, sqrt(3)/2]],
    "sc": [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
    "bcc": [[-1, 1, 1], [1, -1, 1], [1, 1, -1]],
    "fcc": [[0, 1, 1], [1, 0, 1], [1, 1, 0]],
}

data = {}
for name, vectors in lattices.items():
    cell = glc.unit_cell(*vectors)
    cell.add_site([0] * len(vectors))
    for spin in (0.5, 1):
        model = glc.model(cell, spin=spin)
        model.add_exchange(glc.neighbours(cell), -2)

        # Order 9 gives the susceptibility through β⁸.
        calc = glc.high_temperature(model, order=9, algorithm="abstract_graphs", arithmetic="rational")
        calc.add_observable("Sz", glc.spin("z"))
        result = calc.run(threads=8)
        data[f"{name},{spin}"] = {"chi": result.susceptibility("Sz").coefficients_text,
                                  "C": result.heat_capacity().coefficients_text}

with open("result.json", "w") as f:
    json.dump(data, f)
