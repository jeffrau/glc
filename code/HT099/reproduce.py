"""Dalton, Proc. Phys. Soc. 88, 659 (1966). Ising and Heisenberg ferromagnets with
second-neighbour exchange.

    -βH = 4 K1 Σ_nn S_i·S_j + 4 K2 Σ_nnn S_i·S_j + (βmH/S) Σ_i S_zi,  K_r = J_r/(2 S² kT),
or the same with S_zi S_zj in place of S_i·S_j for the Ising model. Spin 1/2 on the fcc, simple
cubic, bcc, triangular and square lattices. Series in K1 and K2 for log Z per spin at zero
field, through order six, and for the zero-field susceptibility, through order five.
"""
import json
from math import sqrt
import glc

lattices = {
    "fcc": [[0, 1, 1], [1, 0, 1], [1, 1, 0]],
    "sc":  [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
    "bcc": [[-1, 1, 1], [1, -1, 1], [1, 1, -1]],
    "tr":  [[1, 0], [1/2, sqrt(3)/2]],
    "sq":  [[1, 0], [0, 1]],
}
# At order n the terms are K1ⁿ⁻ˢ K2ˢ with s from 0 to n ≤ 6. Seven ratios K2/K1 fix them.
couplings = [(1, 0), (1, 1), (1, -1), (1, 2), (1, -2), (2, 1), (2, -1)]

data = {}
for lattice, vectors in lattices.items():
    cell = glc.unit_cell(*vectors)
    cell.add_site([0]*len(vectors))
    for kind in ["Ising", "Heisenberg"]:
        data[f"{lattice}/{kind}"] = []
        for K1, K2 in couplings:
            model = glc.model(cell, spin=0.5)
            for shell, K in [(1, K1), (2, K2)]:
                if K:
                    ising = [[0, 0, 0], [0, 0, 0], [0, 0, -4*K]]
                    model.add_exchange(glc.neighbours(cell, shell=shell),
                                       ising if kind == "Ising" else -4*K)
            # Order 7 gives the susceptibility through K⁵. Two powers of β belong to the field.
            calc = glc.high_temperature(model, order=7, algorithm="abstract_graphs",
                                        arithmetic="rational")
            calc.add_observable("Sz", glc.spin("z"))
            result = calc.run(threads=8)
            data[f"{lattice}/{kind}"].append({
                "K1": K1, "K2": K2,
                "log Z": result.log_partition().coefficients_text,
                "chi": result.susceptibility("Sz").coefficients_text})

with open("result.json", "w") as f:
    json.dump(data, f)
