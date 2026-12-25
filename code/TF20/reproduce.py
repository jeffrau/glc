"""Jahromi, Masoudi, Kargarian and Schmidt, Phys. Rev. B 88, 214411 (2013), Appendices A-C.

Topological colour code on the honeycomb lattice with a magnetic field and an Ising coupling,
Eqs. (1) and (3), with Pauli matrices σ,
    H = -J Σ_p (X_p + Z_p) - Σ_α [h_α Σ_i σᵅ_i + j_α Σ_<ij> σᵅ_i σᵅ_j].
X_p and Z_p are the products of σˣ and σᶻ over the six spins of the hexagon p. They commute,
and at h = j = 0 every one is +1. For weak h or j the series are written for the hexagons,
which form a triangular lattice. Hexagon p has a pseudospin τᶻ_p = ±1 that a perturbation
flips. All weak-coupling series have J = 1/2, where one flip of X_p or Z_p costs energy 1.
"""
import json
from math import sqrt
import numpy as np
import glc

data = {}

# Appendix A, pure j_z or pure j_y. The two spins of a bond belong together to two hexagons,
# and each also to a third one. The bond term flips just the third ones, which are second
# neighbours. The hexagons then form three separate triangular lattices, Eq. (7), each with
#     H = -(c/2) Σ_p τᶻ_p - j Σ_<pq> τˣ_p τˣ_q.
#   j_z: only X_p is flipped, and c = 1. Z_p = 1 everywhere adds a constant -1/2 per hexagon.
#   j_y: X_p and Z_p are flipped together, and c = 2. The coupling also changes sign. Three
#        bond terms around a hexagon multiply to Π σʸ = -X_p Z_p = -1 and not to +1.
# In terms of S = τ/2 the field is c and the exchange is -4j or 4j. GLC expands in the
# exchange, so j is set to one.
for name, field, exchange in [("jz", 1, -4), ("jy", 2, 4)]:
    cell = glc.unit_cell([1, 0], [1/2, sqrt(3)/2])
    cell.add_site([0, 0])
    model = glc.model(cell, spin=0.5, field=[0, 0, field])
    model.add_exchange(glc.neighbours(cell), [[exchange, 0, 0], [0, 0, 0], [0, 0, 0]])
    calc = glc.ising(model, axes=[[0, 0, 1]], order=5, algorithm="sites", symmetry=True,
                     arithmetic="rational")
    if name == "jz":
        calc.add_excitations()  # the paper's gap for j_y is that of a single X_p or Z_p
    result = calc.run()
    data[name] = {"energy": result.energy.coefficients_text}
    if name == "jz":
        data[name]["gap"] = result.band_series([0, 0]).coefficients_text  # at zero momentum

# Appendices B and C at weak field, pure h_x or pure h_y. σ_i flips the three hexagons around
# spin i, a triangle of the triangular lattice, up or down for the two sublattices of spins.
#   h_x: only Z_p is flipped, at a cost of 1.
#   h_y: X_p and Z_p are flipped together, at a cost of 2. The six σʸ around a hexagon
#        multiply to -X_p Z_p = -1. This holds if the up and down triangles have opposite
#        signs, because a hexagon has three of each.
# GLC couples sites in pairs, so a triangle of three sites does not fit. The lattice is taken
# as a cylinder of w sites around, and one column of w pseudospins is one GLC site with 2ʷ
# states. A term of order n goes around the cylinder only for n ≥ w. So w = 7 is exact for the
# energy through order 6, and w = 6 for the gap through order 4. The gap needs a multiple of
# three. For h_y the flipped hexagon has its lowest energy at a corner of the Brillouin zone.
def cylinder(w, cost, down):
    states = np.arange(2**w)  # bit i is set if pseudospin i of the column is flipped
    flipped = [int(state).bit_count() for state in states]
    operators = {}
    for i in range(w):
        site, pair = 1 << i, 1 << i | 1 << (i + 1) % w
        operators[f"site {i}"] = np.eye(2**w)[states ^ site]
        operators[f"pair {i}"] = np.eye(2**w)[states ^ pair]
    model = glc.model()
    column = model.add_local(np.diag(flipped)*cost, operators)
    for i in range(w):
        # An up triangle has sites i and i+1 of one column and i of the next. A down triangle
        # has site i+1 of one column and i and i+1 of the next. The field is set to one.
        model.add_product(column, f"pair {i}", column, f"site {i}", [1], -1)
        model.add_product(column, f"site {(i+1) % w}", column, f"pair {i}", [1], down)
    return model

for name, cost, down in [("hx", 1, -1), ("hy", 2, 1)]:
    result = glc.local_product(cylinder(7, cost, down), order=6).run(threads=8)
    energy = result.energy_per_cell.coefficients
    calc = glc.local_product(cylinder(6, cost, down), order=4)
    calc.add_excitations()
    # At zero momentum along the cylinder, one branch for each momentum around it.
    branches = calc.run(threads=8).branches([0])
    data[name] = {"energy": energy, "gap": [branch["energy"] for branch in branches]}

# Appendix C at strong field h_y = 1/2, in powers of J. With X_p Z_p = -Y_p, Eq. (8) is
#     H = -h_y Σ_i σʸ_i - J Σ_p X_p (1 - Y_p).
# Y_p is conserved and is +1 for the polarized state, where J has no effect. One reversed spin
# makes Y_p = -1 on its three hexagons, and there X_p acts with amplitude -2J. The states are
# labelled by the set of hexagons on which X_p has acted, as the bits of a number from 0 to 7.
# With 0, 1, 2 or 3 of them, 1, 5, 9 or 9 spins are reversed, at a cost of 2h_y = 1 each.
reversed_spins = [1, 5, 9, 9]
energy = np.diag([reversed_spins[state.bit_count()] for state in range(8)])
flips = [[-2*((a ^ b).bit_count() == 1) for a in range(8)] for b in range(8)]
model = glc.model()
model.add_local(energy, {"1": np.eye(8)}, v=flips)
result = glc.local_product(model, order=16).run()
data["polarized"] = {"gap": result.energy_per_cell.coefficients}

with open("result.json", "w") as f:
    json.dump(data, f)
