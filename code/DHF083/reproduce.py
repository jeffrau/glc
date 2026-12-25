"""Ross, Savary, Gaulin and Balents, Phys. Rev. X 1, 021002 (2011). Yb2Ti2O7.

Pseudospin 1/2 on the pyrochlore lattice, in cubic axes, Eq. (1), with J_ij from Eq. (2),
    H = Σ_<ij> S_i·J_ij·S_j - μ_B Σ_i H·g_i·S_i,
or in the local axes of each spin, Eq. (4),
    H = Σ_<ij> { Jzz Sᶻ_i Sᶻ_j - J± (S⁺_i S⁻_j + S⁻_i S⁺_j) + J±± (γ_ij S⁺_i S⁺_j + h.c.)
                 + Jz± [Sᶻ_i (ζ_ij S⁺_j + ζ*_ij S⁻_j) + (i ↔ j)] }.
Three calculations:
  1. The susceptibility through 1/T², which gives the Curie-Weiss temperature (Appendix B).
  2. The coupling of third neighbours at order Jz±² among the spin-ice states, Eq. (G2).
  3. The ring exchange at order J±³ on a hexagon of alternating spins, Eq. (G1).
"""
import json
from itertools import product
import numpy as np
import glc

# Local axes of the four spins of a tetrahedron, Eq. (A1). The spins lie along z from its centre.
z = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]]) / np.sqrt(3)
x = np.array([[-2, 1, 1], [-2, -1, -1], [2, 1, -1], [2, -1, 1]]) / np.sqrt(6)
y = np.cross(z, x)
basis = np.sqrt(3)/8 * z  # positions, in units of the cubic lattice constant
u, v, w = np.array([[0, 1, 1], [1, 0, 1], [1, 1, 0]]) / 2  # primitive lattice vectors

# Phases ζ_ij between the four spins, Eq. (A2), with γ = -ζ*.
p = np.exp(1j*np.pi/3)
zeta = [[0, -1, p, 1/p], [-1, 0, 1/p, p], [p, 1/p, 0, -1], [1/p, p, -1, 0]]

def local_exchange(Jzz, Jpm, Jpp, Jzpm, i, j):
    """Matrix J with S_i·J·S_j equal to the exchange in Eq. (4)."""
    c, s = -np.real(zeta[i][j]), np.imag(zeta[i][j])  # γ_ij = c + i s
    return [[2*(-Jpm + Jpp*c), -2*Jpp*s, -2*Jzpm*c],
            [-2*Jpp*s, 2*(-Jpm - Jpp*c), -2*Jzpm*s],
            [-2*Jzpm*c, -2*Jzpm*s, Jzz]]

# Cubic rotations of Appendix A, J_ij = R_ij J_01 R_ij^T, built from the
# rotations by 2π/3 about [1, 1, 1] and [1, -1, -1].
A = np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]])
B = np.diag([1, -1, -1]) @ A @ np.diag([1, -1, -1])
rotation = {(0, 1): np.eye(3), (0, 2): A, (0, 3): A @ A, (2, 1): B @ B, (3, 1): B, (2, 3): B @ B @ A}

def cubic_exchange(J1, J2, J3, J4, i, j):
    J01 = np.array([[J2, J4, J4], [-J4, J1, J3], [-J4, J3, J1]])  # Eq. (2)
    if (i, j) in rotation:
        return (rotation[i, j] @ J01 @ rotation[i, j].T).tolist()
    return (rotation[j, i] @ J01.T @ rotation[j, i].T).tolist()

# 1. Susceptibility per spin along a cubic axis, in units of μ_B².
def susceptibility(exchange, couplings, gxy, gz):
    cell = glc.unit_cell(u, v, w)
    spins = [cell.add_site(r) for r in basis]
    model = glc.model(cell, spin=0.5)
    for i, spin in enumerate(spins):
        if exchange is local_exchange:
            # The columns of g are the moments of Sˣ, Sʸ and Sᶻ along the local axes.
            g = np.column_stack([gxy*x[i], gxy*y[i], gz*z[i]])
        else:
            g = gxy*np.eye(3) + (gz - gxy)*np.outer(z[i], z[i])
        model.set_g(spin, g.tolist())
    for bond in glc.neighbours(cell):
        model.add_exchange(bond, exchange(*couplings, bond.a.index, bond.b.index))
    # The order counts two powers of 1/T that belong to the field.
    calc = glc.high_temperature(model, order=3)
    calc.add_observable("M", glc.moment([0, 0, 1]))
    return calc.run().susceptibility("M").coefficients

# The 1/T² term is linear in the exchange and quadratic in gxy and gz.
data = {"susceptibility": {}}
for exchange, names in [(cubic_exchange, ["J1", "J2", "J3", "J4"]),
                        (local_exchange, ["Jzz", "Jpm", "Jpp", "Jzpm"])]:
    for name, unit in zip(names, np.eye(4)):  # one exchange at a time
        data["susceptibility"][name] = {f"{gxy},{gz}": susceptibility(exchange, unit, gxy, gz)
                                        for gxy, gz in [(1, 0), (0, 1), (1, 1)]}
# The fit of Eq. (3) in meV, with gz = 1.80 and gxy/gz = 2.4.
data["fit"] = susceptibility(cubic_exchange, [-0.09, -0.22, -0.29, 0.01], 2.4*1.80, 1.80)

# 2. Second-order energy in Jz± for three ice states, with Jzz = 1. A state repeats after one,
# two or three primitive cells, displaced by u. The signs are those of Sᶻ on the four spins.
states = [([u, v, w], [[1, 1, -1, -1]]),
          ([2*u, v, w], [[1, 1, -1, -1], [-1, 1, -1, 1]]),
          ([u + v, 2*u - v, w], [[1, -1, -1, 1], [1, -1, 1, -1], [1, 1, -1, -1]])]
data["ice"] = []
for vectors, signs in states:
    cell = glc.unit_cell(*vectors)
    for k in range(len(signs)):
        for r in basis:
            cell.add_site(r + k*u)
    signs = np.ravel(signs)
    model = glc.model(cell, spin=0.5)
    for bond in glc.neighbours(cell):
        model.add_exchange(bond, local_exchange(1, 0, 0, 1, bond.a.index % 4, bond.b.index % 4))
    calc = glc.ising(model, axes=[[0, 0, int(s)] for s in signs], order=2)
    energy = calc.run().energy.coefficients  # per spin

    # Two spins are coupled at this order through a common neighbour j whose spin is flipped.
    # For third neighbours j lies halfway between them. Other third neighbours, across a
    # hexagon, have no spin there. Positions are in units of the cell vectors.
    positions = np.array([site.position for site in cell.sites])
    ZZ = 0
    for bond in glc.neighbours(cell, shell=3):
        a, b = positions[bond.a.index], positions[bond.b.index] + bond.shift
        offset = positions - (a + b)/2
        if np.any(np.all(np.abs(offset - np.round(offset)) < 1e-9, axis=1)):
            ZZ += signs[bond.a.index]*signs[bond.b.index]/4
    data["ice"].append({"energy": energy, "third neighbours ZZ": ZZ/len(signs)})

# 3. A hexagon with Jzz = J± = 1, expanded in J±. The two states with alternating spins have the
# lowest Ising energy, and three exchanges turn one into the other. The other spins of the
# lattice add nothing: in each tetrahedron on a side of the hexagon their Sᶻ cancel.
cell = glc.unit_cell([6])
ring = [cell.add_site([i]) for i in range(6)]
# GLC needs a unique ground state, here the one aligned with a large field. The exchange
# conserves the total Sᶻ, so the field does not affect the alternating states, with total 0.
model = glc.model(cell, spin=0.5, field=[0, 0, 10])
Ising = {}  # the unperturbed part of each bond
for i in range(6):
    bond = model.add_exchange(ring[i], ring[(i+1) % 6], [0], [[-2, 0, 0], [0, -2, 0], [0, 0, 1]])
    Ising[bond] = [[0, 0, 0], [0, 0, 0], [0, 0, 1]]
calc = glc.local_product(model, blocks=[ring], reference_exchanges=Ising, order=3)
# In order of energy there are 1 + 6 + 15 states with none, one or two spins reversed, then
# the alternating pair.
calc.add_excitations(levels=[[22, 23]])
point = calc.run().band_branches([[0]])[0]
data["ring"] = [branch["energy"] for branch in point["branches"]]

with open("result.json", "w") as f:
    json.dump(data, f)
