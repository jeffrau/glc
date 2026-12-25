"""Tucker, Solid State Communications 25, 367 (1978), Table 3. Sixth moment on the fcc lattice.

Spin-1/2 Heisenberg model H = -J Σ S_i·S_j over nearest-neighbour bonds, at infinite
temperature. The moment of the spin correlation at separation R is
    M(R) = <[H,[H,[H,[H,[H,[H, Sᶻ_R]]]]]] Sᶻ_0>,  ħ = 1.
Eq. (1) gives the normalized sixth moment as (1/X) (J/2)⁶ Σ_R σ(R) exp(ik·R), X = S(S+1)/3,
so σ(R) = M(R) for J = 2. The paper does not print H. This sign and factor are those of
Tucker, J. Phys. C 11, 521 (1978), and they give the numbers of Table 3.
"""
import json
import glc

J = 2
cell = glc.unit_cell([0, 1, 1], [1, 0, 1], [1, 1, 0])
cell.add_site([0, 0, 0])
model = glc.model(cell, spin=0.5)
model.add_exchange(glc.neighbours(cell), -J)
calc = glc.frequency_moments(model, order=6)
calc.add_observable("Sz", glc.spin("z"))
result = calc.run()

data = {}
for x, y, z in [(0, 0, 0), (1, 1, 0), (2, 0, 0), (2, 1, 1), (2, 2, 0),
                (2, 2, 2), (3, 1, 0), (3, 2, 1), (3, 3, 0)]:
    R = [(y + z - x)//2, (z + x - y)//2, (x + y - z)//2]  # in primitive vectors
    data[f"{x}{y}{z}"] = result.frequency_correlation("Sz", delta=R)[6].real

with open("result.json", "w") as f:
    json.dump(data, f)
