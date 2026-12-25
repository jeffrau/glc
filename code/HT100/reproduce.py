"""Dalton and Wood, Proc. Phys. Soc. 90, 459 (1967). Spin-1/2 anisotropic Heisenberg ferromagnet.

    H = -(2J/S²) Σ_<ij> [Sᶻ_i Sᶻ_j + η (Sˣ_i Sˣ_j + Sʸ_i Sʸ_j)] - (mB/S) Σ_i Sᶻ_i,  S = 1/2,
with nearest neighbours on the chain, square, simple cubic, bcc and triangular lattices.
Here each pair counts once. The paper sums over i and j, which gives the factor 2.
Series in K = 2J/kT for log Z per spin at zero field and for the zero-field susceptibility along
z, through order five, at η = 0 (Ising), 1/4, 1/2, 3/4 and 1 (Heisenberg).
"""
import json
from math import sqrt
import glc

lattices = {
    "1":   [[1]],
    "2":   [[1, 0], [0, 1]],
    "3":   [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
    "bcc": [[-1, 1, 1], [1, -1, 1], [1, 1, -1]],
    "tri": [[1, 0], [1/2, sqrt(3)/2]],
}

data = {}
for name, vectors in lattices.items():
    cell = glc.unit_cell(*vectors)
    cell.add_site([0]*len(vectors))
    for eta4 in range(5):  # 4η
        model = glc.model(cell, spin=0.5)
        # In units of 2J, so that K is 1/T. The exchange is -(1/S²) diag(η, η, 1).
        model.add_exchange(glc.neighbours(cell), [[-eta4, 0, 0], [0, -eta4, 0], [0, 0, -4]])
        # Order 7 gives the susceptibility through K⁵, since two powers of β belong to the field.
        calc = glc.high_temperature(model, order=7, algorithm="abstract_graphs",
                                    arithmetic="rational")
        calc.add_observable("Sz/S", glc.spin([0, 0, 2]))
        result = calc.run()
        data[f"{name},{eta4}"] = {
            "log Z": result.log_partition().coefficients_text,
            "chi": result.susceptibility("Sz/S").coefficients_text}

with open("result.json", "w") as f:
    json.dump(data, f)
