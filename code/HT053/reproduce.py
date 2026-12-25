"""Dekeyser and Rogiers, Physica A 81, 72 (1975). The spin-1 model of Eq. (1), due to Takagi,

    H = -J Σ_<ij> (a†_i a_j + a†_j a_i) - H1 Σ_i Sᶻ_i - H2 Σ_i (Sᶻ_i)²,
at H1 = H2 = 0 and J = 1, on the fcc, bcc, sc and triangular lattices.
a† and a change Sᶻ between 0 and +1 and give zero on the state Sᶻ = -1.
High-temperature series in β for ln Z and for the fluctuation of a + a†, through β⁴.
The paper has ln Z through β¹¹ and the fluctuation through β¹⁰, also in the fields H1 and H2.
"""
import json
from math import sqrt
import glc

lattices = {
    "sc": [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
    "bcc": [[-1, 1, 1], [1, -1, 1], [1, 1, -1]],
    "tri": [[1, 0], [1/2, sqrt(3)/2]],
    "fcc": [[0, 1, 1], [1, 0, 1], [1, 1, 0]],
}
# X = a + a† and Y = -i(a† - a) are Pauli matrices on the states Sᶻ = +1, 0. The third state is -1.
X = [[0, 1, 0], [1, 0, 0], [0, 0, 0]]
Y = [[0, -1j, 0], [1j, 0, 0], [0, 0, 0]]
no_field = [[0, 0, 0], [0, 0, 0], [0, 0, 0]]

data = {}
for name, vectors in lattices.items():
    model = glc.model(glc.unit_cell(*vectors))
    site = model.add_local(no_field, {"X": X, "Y": Y}, [0]*len(vectors))
    # a†_i a_j + a†_j a_i = (X_i X_j + Y_i Y_j)/2
    bonds = glc.neighbours(model.cell)
    model.add_product(bonds, "X", "X", -1/2)
    model.add_product(bonds, "Y", "Y", -1/2)

    calc = glc.high_temperature(model, order=4)
    calc.add_static_structure_factor({"X": glc.operator(site, "X")})
    result = calc.run()
    data[name] = {"ln Z": result.log_partition(per="cell").coefficients,
                  "variance of X": result.variance("X", per="cell").coefficients}

with open("result.json", "w") as f:
    json.dump(data, f)
