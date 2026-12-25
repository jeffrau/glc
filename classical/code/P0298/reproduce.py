"""Dimitrova, arXiv:1104.0037v2 (2013), Eq. (21).

Ising model on the square lattice with random bonds, Eqs. (1)-(2),
    H = -Σ_<xy> J_xy s_x s_y,  s = ±1,
where each J_xy is drawn from a normal distribution with mean 0 and variance J² = 1.
The paper expands the average free energy per site in powers of β = 1/T.

Here all bonds are equal, J_xy = 1. GLC gives log Z in powers of β for
1. a single bond, through β^18. This gives tanh β, the weight of one bond.
2. the square lattice, through β^8. This gives the number of closed loops with 4, 6 and 8 bonds.
compare.py combines them and averages over the J_xy.
"""
import json
import glc
import glc.experimental as ex

model = glc.model()
a, b = model.add_spin(glc.classical_ising()), model.add_spin(glc.classical_ising())
model.add_exchange(a, b, [0], -1)
bond = glc.high_temperature(model, order=18, arithmetic="rational").run()

cell = glc.unit_cell([1, 0], [0, 1])
cell.add_site([0, 0])
model = glc.model(cell, spin=glc.classical_ising())
model.add_exchange(glc.neighbours(cell), -1)
square = ex.renormalized_high_temperature(model, order=8, arithmetic="rational").run()

data = {"bond": [str(c) for c in bond.log_partition(per="cell").coefficients],
        "square": [str(c) for c in square.log_partition().coefficients]}  # per site
with open("result.json", "w") as f:
    json.dump(data, f)
