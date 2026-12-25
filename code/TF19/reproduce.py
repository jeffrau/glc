"""Dusuel, Kamfor, Orús, Schmidt and Vidal, Phys. Rev. Lett. 106, 107203 (2011),
supplementary Eqs. (1) and (2), for a field along z only.

Toric code in a uniform field, with spins on the links of the square lattice,
    H = -J Σ_s A_s - J Σ_p B_p - Σ_i h·σ_i.
A_s is the product of σˣ over the four links at the vertex s, and B_p is the product of σᶻ
around the plaquette p. Expanded in h_z at J = 1/2 and h_x = h_y = 0. Ground-state energy and
gap of a single charge.

σᶻ_i commutes with every B_p, so B_p = 1 stays. It changes the sign of A_s at both ends of the
link i. With τᶻ_s = A_s this is the Ising model in a transverse field on the vertices,
    H = -J Σ_s τᶻ_s - h_z Σ_<st> τˣ_s τˣ_t - J (number of plaquettes).
"""
import json
import glc

cell = glc.unit_cell([1, 0], [0, 1])
cell.add_site([0, 0])
# In terms of S = τ/2 the field is 2J = 1 and the exchange -4h_z. GLC expands in the
# exchange, so h_z is set to one.
model = glc.model(cell, spin=0.5, field=[0, 0, 1])
model.add_exchange(glc.neighbours(cell), [[-4, 0, 0], [0, 0, 0], [0, 0, 0]])

# The paper gives the energy through order 10 and the gap through order 8.
energy = glc.high_field(model, order=10, symmetry=True).run(threads=8).energy_per_cell
calc = glc.high_field(model, order=8, symmetry=True)
calc.add_excitations()
gap = calc.run(threads=8).band_series([0, 0])  # at zero momentum

with open("result.json", "w") as f:
    json.dump({"energy": energy.coefficients, "gap": gap.coefficients}, f)
