"""Smith et al., Phys. Rev. Lett. 135, 086702 (2025), Supplemental Material, Fig. S13(e).

Pseudospin 1/2 on the pyrochlore lattice of Ce2Hf2O7, in local axes, Eq. (4) with θ = 0,
    H = Σ_<ij> [Jx Sˣ_i Sˣ_j + Jy Sʸ_i Sʸ_j + Jz Sᶻ_i Sᶻ_j] - g_z μ_B Σ_i (h·z_i) Sᶻ_i.
Numerical linked cluster expansion through four tetrahedra for the magnetization along a field
of 0.01 T in the [110] direction. Order 0 is a single spin.
"""
import csv
import json
from itertools import combinations
import numpy as np
import glc

# Parameters "A" with (Jx, Jy, Jz) = (Ja, Jb, Jc). The figure also has (Jb, Ja, Jc). It gives the
# same magnetization, since a quarter turn about each local z axis exchanges x and y.
J = [0.050, 0.021, 0.004]  # meV
g = 2.11
h = 0.01  # tesla
mu_B = 0.05788381806  # meV/T
k_B = 0.08617333262145  # meV/K

# Component of the field direction along the local z axis of each of the four spins.
z = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]]) / np.sqrt(3)
along_z = z @ [1, 1, 0] / np.sqrt(2)

cell = glc.unit_cell([0, 1, 1], [1, 0, 1], [1, 1, 0], coordinates="fractional")
model = glc.model(cell)
positions = [[0, 0, 0], [1/2, 0, 0], [0, 1/2, 0], [0, 0, 1/2]]
spins = [model.add_spin(0.5, r, field=[0, 0, g*mu_B*h*c]) for r, c in zip(positions, along_z)]

# Each tetrahedron as the cells of its four spins. One lies inside a cell and one joins four.
tetrahedra = [[[0, 0, 0]]*4, [[0, 0, 0], [-1, 0, 0], [0, -1, 0], [0, 0, -1]]]
for shifts in tetrahedra:
    for i, j in combinations(range(4), 2):
        model.add_exchange(spins[i], spins[j], np.subtract(shifts[j], shifts[i]).tolist(),
                           np.diag(J).tolist())
units = glc.units([[s.at(shift) for s, shift in zip(spins, shifts)] for shifts in tetrahedra])

# Evaluate at the temperatures (K) read from the figure.
with open("reference.csv") as f:
    temperatures = sorted({float(row["x"]) for row in csv.DictReader(f)})

calc = glc.nlce(model, expansion=units, order=4, betas=[1/(k_B*T) for T in temperatures])
# Moment along the field in units of μ_B.
calc.add_expectation("M", glc.spin("z", weights=(g*along_z).tolist()))
result = calc.run(threads=8)

data = {"T": temperatures, "M": result.expectation("M").at_order(4)}  # per Ce
with open("result.json", "w") as f:
    json.dump(data, f)
