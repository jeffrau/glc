"""Yao, Loh, Carlson and Ma, Phys. Rev. B 78, 024428 (2008), arXiv:0802.2719.
Triangular kagome lattice, phase XI, Sec. IV D.

In this ground state every triangle of b spins has either no down spin or two, and the second
case has the relative weight x = 1/2. Each b spin is a bond of a honeycomb lattice, so the
down spins form closed loops on it, and a loop of l bonds has the weight x^l. This is the
high-temperature expansion of the honeycomb Ising ferromagnet, Eq. (43),
    H = -J Σ_<ij> σ_i σ_j,  σ = ±1,  x = tanh K,  K = βJ.
Here ln Z per unit cell of two sites is expanded in K through K¹².
"""
import json
import glc

cell = glc.unit_cell([1, 0], [0, 1])  # Only the connections matter, not the angles.
A, B = cell.add_site([0, 0]), cell.add_site([1/3, 1/3])
model = glc.model(cell, spin=0.5)
for shift in ([0, 0], [-1, 0], [0, -1]):
    model.add_exchange(A, B, shift, [[0, 0, 0], [0, 0, 0], [0, 0, -4]])  # J = 1, σ = 2Sᶻ

calc = glc.high_temperature(model, order=12, algorithm="abstract_graphs", arithmetic="rational")
log_Z = calc.run(threads=8).log_partition(per="cell").coefficients_text

with open("result.json", "w") as f:
    json.dump(log_Z, f)
