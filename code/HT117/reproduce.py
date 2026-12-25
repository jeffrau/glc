"""Böhm, Leschke, Henneke, Viswanath, Stolze and Müller, Phys. Rev. B 49, 417 (1994), Fig. 1.

Spin-1/2 model on the square lattice (inset of the figure), Eq. (1),
    H = -Σ_<ij> [J (Sˣ_i Sˣ_j + Sʸ_i Sʸ_j) + Jz Sᶻ_i Sᶻ_j],
with Jz = J, as the text on p. 420 says of the inset.
Moments of the normalized correlations at infinite temperature, Eq. (4),
    <Sˣ_0(t) Sˣ_R> / <Sˣ_0 Sˣ_0> = Σ_k (-1)ᵏ M_2k(R) t²ᵏ / (2k)!,
through order 14, for one spin and for the total spin of a chain along (1, 1).
"""
import json
import glc

# The figure gives no unit for Δ. In the main plot Δ_1 = M_2 = 4 for the isotropic chain,
# where M_2 = J². So the unit is J²/4, and J = 2.
J = 2

cell = glc.unit_cell([1, 0], [0, 1])
cell.add_site([0, 0])
model = glc.model(cell, spin=0.5)
model.add_exchange(glc.neighbours(cell), [[-J, 0, 0], [0, -J, 0], [0, 0, -J]])

calc = glc.frequency_moments(model, order=14)
calc.add_observable("x", glc.spin([2, 0, 0]))  # 2Sˣ has unit variance.
result = calc.run()

# Correlations with the spin at (j, j). They vanish beyond a distance of seven bonds.
M = {j: result.frequency_correlation("x", delta=[j, j]).real for j in range(-3, 4)}

with open("result.json", "w") as f:
    json.dump({"site": M[0], "diagonal": [sum(terms) for terms in zip(*M.values())]}, f)
