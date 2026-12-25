"""Farrell, Morita and Meijer, J. Chem. Phys. 45, 349 (1966). AB alloy, simple cubic and bcc.

Section VI writes the alloy as an Ising model. U = ±1 marks a site with the right or the wrong
atom, and the Boltzmann weight is exp(K Σ_<ij> U_i U_j + h Σ_i U_i) with K = V/2kT and h = H/kT.
Double series for ln Z per site in K and h.
"""
import json
from math import factorial
import glc
import glc.experimental as ex

lattices = {"sc": [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
            "bcc": [[-1, 1, 1], [1, -1, 1], [1, 1, -1]]}

data = {}
for lattice, vectors in lattices.items():
    cell = glc.unit_cell(*vectors)
    cell.add_site([0, 0, 0])
    model = glc.model(cell, spin=glc.classical_ising())
    model.add_exchange(glc.neighbours(cell), -1)

    # The paper stops at K⁶, whose coefficient goes up to λ¹² with λ = <U>. That needs K⁶ h¹².
    # The order counts the powers of K and h together.
    calc = ex.renormalized_high_temperature(model, order=18, field_order=12, arithmetic="rational")
    calc.add_observable("U", glc.spin("z"))
    result = calc.run(threads=8)

    # The coefficient of hⁿ is the nth field derivative over n!. Odd powers vanish.
    data[lattice] = {0: [str(c) for c in result.log_partition().coefficients]}
    for n in range(2, 13, 2):
        derivative = result.field_derivative("U", n).coefficients[n:]
        data[lattice][n] = [str(c / factorial(n)) for c in derivative]

with open("result.json", "w") as f:
    json.dump(data, f)
