"""Flynn and Singh, Phys. Rev. B 100, 121108 (2019), Fig. 2(b). Spin-1/2 kagome antiferromagnet, Eq. (1),

    H = -B Σ_i Sˣ_i + Σ_<ij> [J S_i·S_j + D_ij·(S_i × S_j)],
with J = B/10 and |D| = J/10. Expansion in 1/B about the polarized state for the energy of a
single flipped spin (a magnon), to order 13. The paper does not give its order.

The arrows of Fig. 1 run clockwise around every triangle and give the order of i and j. D_ij has a
part D_p that points away from the centre of the triangle and a part D_z along +z, with D_p = D_z.
The caption of Fig. 1 says that D_z alternates between triangles. Here it is the same on all of
them, as the two-fold rotation about each spin requires. With the field along x the two choices
differ by about 10⁻⁶ B in energy, which no figure can show.
"""
import json
import numpy as np
import glc

J = 0.1  # in units of B
Dp = Dz = 0.01/np.sqrt(2)

# Bravais vectors of the paper. Neighbouring spins are a distance 1 apart.
a1, a2 = np.array([2, 0]), np.array([1, np.sqrt(3)])
cell = glc.unit_cell(a1.tolist(), a2.tolist(), coordinates="fractional")
position = np.array([[0, 0], [0.5, 0], [0, 0.5]])
spins = [cell.add_site(r.tolist()) for r in position]
model = glc.model(cell, spin=0.5, field=[1, 0, 0])

# Clockwise around an upward triangle. The downward triangle has the same bonds reversed.
for i, j in [(0, 2), (2, 1), (1, 0)]:
    for direction in (1, -1):
        step = direction*(position[j] - position[i])
        x, y = step @ np.array([a1, a2])
        Dx, Dy = -Dp*y, Dp*x  # to the left of the bond, which is away from the centre
        shift = np.rint(step - (position[j] - position[i])).astype(int).tolist()
        model.add_exchange(spins[i], spins[j], shift,
                           [[J, Dz, -Dy], [-Dz, J, Dx], [Dy, -Dx, J]])

# In the polarized state the DM terms of the four bonds at each spin cancel, so it is an exact
# eigenstate. GLC can then follow one flipped spin through the infinite lattice ("virtual").
calc = glc.high_field(model, order=13, algorithm="virtual")
calc.add_excitations()
result = calc.run(threads=8)

# Hopping between sublattices i and j, R unit cells apart, at orders 0 to 13.
hopping = [{"i": i, "j": j, "R": R[:2], "real": [t.real for t in terms], "imag": [t.imag for t in terms]}
           for (i, j, R), terms in result.hopping.items()]
with open("result.json", "w") as f:
    json.dump(hopping, f)
