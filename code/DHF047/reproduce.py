"""Samimi, Duft, Adelhardt, Schmidt and Jahromi, arXiv:2412.17495. Bilayer Kitaev-Heisenberg model.

Two honeycomb layers of spin 1/2, one directly above the other, Eqs. (1) and (2),
    H = Σ_i S_{i,1}·S_{i,2} + λ Σ_n Σ_<ij>_α (cosθ Sᵅ_{i,n} Sᵅ_{j,n} + sinθ S_{i,n}·S_{j,n}),
with α = x, y, z for the three bond directions and n = 1, 2 for the layers. The exchange on
the rungs between the layers is 1. Ground-state energy at θ = 138°, expanded in λ about
decoupled rungs (Appendix B).
"""
import json
from math import cos, radians, sin
import glc

theta = radians(138)
K, J = cos(theta), sin(theta)

cell = glc.unit_cell([1, 0], [0, 1])
# One rung on each sublattice of the honeycomb, with a spin in each layer.
# Only the connections between cells matter, so every position is left at the origin.
a = [cell.add_site([0, 0]) for layer in (1, 2)]
b = [cell.add_site([0, 0]) for layer in (1, 2)]
model = glc.model(cell, spin=0.5)
for rung in (a, b):
    model.add_exchange(*rung, [0, 0], 1)
# The x, y and z bonds lead from a to b in these cells.
for axis, shift in enumerate([[0, 0], [1, 0], [0, 1]]):
    exchange = [[J, 0, 0], [0, J, 0], [0, 0, J]]
    exchange[axis][axis] += K
    for layer in range(2):
        model.add_exchange(a[layer], b[layer], shift, exchange)

# Exchange inside a rung is the unperturbed part. The rest is multiplied by λ.
calc = glc.local_product(model, blocks=[a, b], order=8)
energy = calc.run(threads=8).energy.coefficients  # per spin

with open("result.json", "w") as f:
    json.dump(energy, f)
