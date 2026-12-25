"""Suzuki, Yamada and Suga, Phys. Rev. B 103, 224425 (2021). Heisenberg-Γ model on the honeycomb.

    H = t (H_x + H_y) + (1 - 2t) H_z,
    H_γ = Σ_<ij>_γ [J S_i·S_j + Γ (Sᵅ_i Sᵝ_j + Sᵝ_i Sᵅ_j)],  J = -cosθ, Γ = sinθ.
γ = x, y, z is the direction of the bond, and α and β are the other two components.
Ground-state energy for spin 1/2 of H/(1 - 2t) = H_z + λ (H_x + H_y), Eq. (4), with
λ = t/(1 - 2t), expanded in λ about decoupled dimers on the z bonds. The dimers start in
their lowest level, the singlet or one of the triplet states.
"""
import json
from math import cos, pi, sin
import glc

cell = glc.unit_cell([1, 0], [0, 1])
# The two sublattices. Only the connections between cells matter, not the positions.
a, b = cell.add_site([0, 0]), cell.add_site([0, 0])

data = {}
for theta in [0.078, 0.465, 0.629, 1.070, 1.313, 1.750]:  # units of π
    J, Gamma = -cos(pi*theta), sin(pi*theta)
    model = glc.model(cell, spin=0.5)
    # The x, y and z bonds lead from a to b in these cells.
    for axis, shift in enumerate([[1, 0], [0, 1], [0, 0]]):
        i, j = (axis + 1) % 3, (axis + 2) % 3
        exchange = [[J, 0, 0], [0, J, 0], [0, 0, J]]
        exchange[i][j] = exchange[j][i] = Gamma
        model.add_exchange(a, b, shift, exchange)
    # The z bond lies inside the block, so it is the unperturbed part. The paper goes to order 8.
    calc = glc.local_product(model, blocks=[[a, b]], order=7, symmetry=True)
    data[theta] = calc.run(threads=8).energy.coefficients  # per spin

with open("result.json", "w") as f:
    json.dump(data, f)
