"""Oitmaa and Singh, Phys. Rev. B 93, 014424 (2016). Antiferromagnets on the kagome lattice.

    H = Σ_<ij> (Sˣ_i Sˣ_j + Sʸ_i Sʸ_j + Δ Sᶻ_i Sᶻ_j)

1. Trimerized state for spin 1 and Δ = 1. Exchange 1 on up triangles and α on down
   triangles, expanded in α about singlets on the up triangles, Eq. (6).
2. Energies of the two 120° states, q = 0 and √3 x √3 (called Q0 and RT3), for spin 1
   and 3/2, Tables I and II. The spins lie in the xy plane. In both states they turn
   by 120° from A to B to C around every up triangle. Around the down triangles they
   turn the same way for Q0 and the opposite way for RT3.
   Use axes that turn with the spins, with local z along the spin and local y along the
   old z. The state is then a ferromagnet, and a bond with turning angle a is, Eqs. (3)-(4),
       Δ Sʸ_i Sʸ_j + cos a (Sˣ_i Sˣ_j + Sᶻ_i Sᶻ_j) + sin a (Sᶻ_i Sˣ_j - Sˣ_i Sᶻ_j).
   The SᶻSᶻ part is unperturbed and the rest is multiplied by λ. A field t (1 - λ) along
   the spins improves convergence and drops out at λ = 1, Eq. (2).
"""
import json
from math import cos, pi, sin, sqrt
import glc

cell = glc.unit_cell([1, 0], [1/2, sqrt(3)/2])
A, B, C = [cell.add_site(r) for r in ([0, 0], [1/2, 0], [1/4, sqrt(3)/4])]
# Each pair of sublattices, and the cell of the second site on a down triangle.
pairs = [(A, B, [-1, 0]), (B, C, [1, -1]), (C, A, [0, 1])]

data = {}

# 1. Trimerized state. Exchange inside a block is unperturbed. The rest carries α.
model = glc.model(cell, spin=1)
model.add_exchange(glc.neighbours(cell), 1)
calc = glc.local_product(model, blocks=[[A, B, C]], order=7, symmetry=True)
data["triangles"] = calc.run(threads=8).energy_per_cell.coefficients

# 2. Ordered states. The paper goes to λ¹² for spin 1 and λ¹⁰ for spin 3/2.
for spin in [1, 1.5]:
    for Delta in [1, 0.8, 0.6, 0.4, 0.2, 0]:
        for state, down in [("RT3", -2*pi/3), ("Q0", 2*pi/3)]:
            model = glc.model(cell, spin=spin)
            for i, j, shift in pairs:
                for r, a in [([0, 0], 2*pi/3), (shift, down)]:
                    model.add_exchange(i, j, r, [[cos(a), 0, -sin(a)],
                                                 [0, Delta, 0],
                                                 [sin(a), 0, cos(a)]])
            for t in [0, 0.5, 1]:
                calc = glc.ising(model, axes=[[0, 0, 1]]*3, order=9, auxiliary_field=t,
                                 algorithm="sites", symmetry=True)
                energy = calc.run(threads=8).energy.coefficients
                data[f"{spin} {Delta} {t} {state}"] = energy

with open("result.json", "w") as f:
    json.dump(data, f)
