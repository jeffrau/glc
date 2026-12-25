"""Noculak et al., Phys. Rev. B 107, 214414 (2023), Appendix C. Pyrochlore magnet, spin 1/2.

    H = J Σ_<ij> S_i·S_j + Σ_<ij> D_ij·(S_i × S_j),  Eq. (1),
between nearest neighbours, with D_01 = D (0, -1, 1) and the other bonds fixed by symmetry.
Zero-field susceptibility per spin to order β² for two of the ordering patterns of Appendix A,
ψ3 in the xy plane and T1⊥ in the xy plane.
"""
import json
from math import sqrt
import numpy as np
import glc

# Sublattice 0 is at the origin, 1 to 3 at the midpoints of the primitive vectors.
cell = glc.unit_cell([0, 1/2, 1/2], [1/2, 0, 1/2], [1/2, 1/2, 0], coordinates="fractional")
for r in ([0, 0, 0], [1/2, 0, 0], [0, 1/2, 0], [0, 0, 1/2]):
    cell.add_site(r)

# √3 times the local z axes. The other directions follow from them.
z = [(1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1)]

# The spin along the pattern, a unit vector on each sublattice.
Sx, Sy, _ = glc.spin_components()
patterns = {
    "psi3": [(zx*Sx - zy*Sy)/sqrt(2) for zx, zy, _ in z],  # the local y axes, Eq. (A2)
    "T1": [(zy*Sx + zx*Sy)/sqrt(2) for zx, zy, _ in z],    # zᶻ vˣʸ in Eq. (A4)
}

data = []
for J, D in [(1, 0), (0, -1), (1, -1)]:
    model = glc.model(cell, spin=0.5)
    for bond in glc.neighbours(cell):
        # z_0 × z_1 = (0, 2, -2), so this is D (0, -1, 1) on the bond 01.
        Dx, Dy, Dz = -D/2 * np.cross(z[bond.a.index], z[bond.b.index])
        # S_a·M·S_b with this matrix is J S_a·S_b + D·(S_a × S_b).
        model.add_exchange(bond, [[J, Dz, -Dy], [-Dz, J, Dx], [Dy, -Dx, J]])
    # χ enters log Z as βχh²/2, so χ through β² takes order 3.
    calc = glc.high_temperature(model, order=3)
    for name, spin in patterns.items():
        calc.add_observable(name, glc.onsite(spin))
    result = calc.run()
    data.append({"J": J, "D": D, **{name: result.susceptibility(name).coefficients for name in patterns}})

with open("result.json", "w") as f:
    json.dump(data, f)
