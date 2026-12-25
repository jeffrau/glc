"""Yamada, Suzuki and Suga, Phys. Rev. B 102, 024415 (2020). K-Γ model on the honeycomb lattice.

    H = Σ_γ Σ_<ij>_γ [K Sᵞ_i Sᵞ_j + Γ (Sᵅ_i Sᵝ_j + Sᵝ_i Sᵅ_j)],  K = -cosθ, Γ = sinθ.
γ = x, y, z is the direction of the bond, and α and β are the other two components.
Ground-state energy for spin 1/2, with the x and y bonds multiplied by λ and expanded about
decoupled dimers on the z bonds, Eqs. (2) to (4). The dimers start in their lowest level,
which is one of the triplet states.
"""
import json
from math import cos, radians, sin
import glc

cell = glc.unit_cell([1, 0], [0, 1])
# The two sublattices. Only the connections between cells matter, not the positions.
a, b = cell.add_site([0, 0]), cell.add_site([0, 0])

data = {}
for theta in [14, 33.7, 83.7, 113.2, 315, 246.8]:  # degrees
    K, Gamma = -cos(radians(theta)), sin(radians(theta))
    model = glc.model(cell, spin=0.5)
    # The x, y and z bonds lead from a to b in these cells.
    for axis, shift in enumerate([[1, 0], [0, 1], [0, 0]]):
        i, j = (axis + 1) % 3, (axis + 2) % 3
        exchange = [[0]*3 for _ in range(3)]
        exchange[axis][axis] = K
        exchange[i][j] = exchange[j][i] = Gamma
        model.add_exchange(a, b, shift, exchange)
    # The z bond lies inside the block, so it is the unperturbed part. The paper goes to order 8.
    calc = glc.local_product(model, blocks=[[a, b]], order=7, symmetry=True)
    data[theta] = calc.run(threads=8).energy.coefficients  # per spin

with open("result.json", "w") as f:
    json.dump(data, f)
