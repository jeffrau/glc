"""Vidal, Dusuel and Schmidt, Phys. Rev. B 79, 033109 (2009), arXiv:0807.0487, Eqs. (5)-(9).

Toric code in a parallel field, with spins on the links of the square lattice, Eq. (1),
    H = -J Σ_s A_s - J Σ_p B_p - h_x Σ_i σˣ_i - h_z Σ_i σᶻ_i.
A_s is the product of σˣ over the four links at the vertex s, and B_p is the product of σᶻ
around the plaquette p. Three expansions of the ground-state energy and the gap:
  z       weak field along z, in powers of h_z at J = 1/2
  strong  strong field h_x = h_z = 2^(-3/2), in powers of J
  mixed   weak field along both axes, for the terms with h_x and h_z at J = 1/2
"""
import json
from functools import reduce
import numpy as np
import glc

data = {}

# Weak field along z. σᶻ_i commutes with every B_p, so B_p = 1 stays. It changes the sign of
# A_s at both ends of the link i. With τᶻ_s = A_s this is an Ising model on the vertices,
#     H = -J Σ_s τᶻ_s - h_z Σ_<st> τˣ_s τˣ_t - J (number of plaquettes).
# In terms of S = τ/2 the field is 2J = 1 and the exchange -4h_z. GLC expands in the
# exchange, so h_z is set to one. The printed fractions are compared exactly.
cell = glc.unit_cell([1, 0], [0, 1])
cell.add_site([0, 0])
model = glc.model(cell, spin=0.5, field=[0, 0, 1])
model.add_exchange(glc.neighbours(cell), [[-4, 0, 0], [0, 0, 0], [0, 0, 0]])
calc = glc.ising(model, axes=[[0, 0, 1]], order=8, algorithm="sites", symmetry=True,
                 arithmetic="rational")
calc.add_excitations()
result = calc.run(threads=8)
data["z"] = {"energy": result.energy_per_cell.coefficients_text,
             "gap": result.band_series([0, 0]).coefficients_text}  # at zero momentum

# GLC couples sites in pairs. A_s and B_p act on four links, so many links are combined into
# one GLC site.

# Strong field. The field term is -½ Σ_i σⁿ_i with n = (x + z)/√2, and one reversed spin costs
# 1. The lattice is cut along its diagonals. A slice holds the vertices with the same x + y and,
# for each of them, the links to the right (number 2i) and up (2i+1). The slice repeats after
# w = 3 vertices. Each A_s or B_p moves by at most one step in x - y, which has period 6, so
# only terms with six or more of them see the period. The orders below stop before that.
w = 3
along, across = np.diag([1, -1]), np.array([[0, 1], [1, 0]])  # basis along n
sigma_x, sigma_z = (along + across)/np.sqrt(2), (along - across)/np.sqrt(2)

def act(sigma, links):
    return reduce(np.kron, [sigma if link in links else np.eye(2) for link in range(2*w)])

operators = {}
for i in range(w):
    right, up = 2*i, 2*i + 1
    operators[f"A out {i}"] = act(sigma_x, [right, up])              # links leaving vertex i
    operators[f"A in {i}"] = act(sigma_x, [2*((i - 1) % w), up])     # links entering it
    operators[f"B out {i}"] = act(sigma_z, [right, up])              # lower left half of B_p
    operators[f"B in {i}"] = act(sigma_z, [right, 2*((i + 1) % w) + 1])  # upper right half
reversed_spins = [state.bit_count() for state in range(2**(2*w))]
model = glc.model()
slice_ = model.add_local(np.diag(reversed_spins) - w*np.eye(2**(2*w)), operators)
for i in range(w):
    model.add_product(slice_, f"A in {i}", slice_, f"A out {i}", [1], -1)
    model.add_product(slice_, f"B out {i}", slice_, f"B in {i}", [1], -1)
energy = glc.local_product(model, order=5).run(threads=8).energy_per_cell.coefficients
calc = glc.local_product(model, order=4)
calc.add_excitations()
branches = calc.run(threads=8).branches([0])  # at zero momentum
data["strong"] = {"energy": energy, "gap": [branch["energy"] for branch in branches]}

# Weak field along both axes. σᶻ_i reverses A_s at both ends of the link i, and σˣ_i reverses
# B_p on both sides of it. Every reversed A_s or B_p costs 2J = 1. On the same link σˣ and σᶻ
# anticommute, and on different links they commute. A strip has w rows of vertices and w - 1
# rows of plaquettes. One GLC site is a column: bits 0 to w-1 are the reversed A_s, and the
# next w-1 bits the reversed B_p to the right of the column. The horizontal links on the two
# edges have only one plaquette and are left out.
def flip(bits, signs=0):
    """Reverses `bits`, after a factor -1 for every reversed one among `signs`."""
    states = range(2**(2*w - 1))
    factors = [(-1)**(state & signs).bit_count() for state in states]
    return np.eye(len(states))[np.array(states) ^ bits] * factors

data["mixed"] = {}
for w in [3, 4]:
    A = [1 << y for y in range(w)]
    B = [1 << (w + y) for y in range(w - 1)]
    data["mixed"][w] = {}
    # GLC expands in the total strength of the field, h_z = 1 and h_x = ratio. The terms of
    # order six or less are polynomials of degree three in the ratio squared.
    for ratio in [0, 0.5, 1, 1.5]:
        inside = np.zeros((2**(2*w - 1), 2**(2*w - 1)))
        operators = {}
        for y in range(w - 1):  # vertical links, between the rows y and y+1
            inside -= flip(A[y] + A[y+1])
            operators[f"x left {y}"] = flip(B[y])
            operators[f"x right {y}"] = flip(B[y], signs=sum(A[y+1:]))
        for y in range(1, w - 1):  # horizontal links in the row y
            inside -= ratio*flip(B[y-1] + B[y])
            operators[f"z left {y}"] = flip(A[y], signs=sum(B[:y]))
            operators[f"z right {y}"] = flip(A[y])
        # The signs make σˣ and σᶻ anticommute on the same link and on no other.
        reversed_ones = np.diag([state.bit_count() for state in range(2**(2*w - 1))])
        model = glc.model()
        column = model.add_local(reversed_ones, operators, v=inside)
        for y in range(w - 1):
            model.add_product(column, f"x left {y}", column, f"x right {y}", [1], -ratio)
        for y in range(1, w - 1):
            model.add_product(column, f"z left {y}", column, f"z right {y}", [1], -1)
        result = glc.local_product(model, order=6).run(threads=8)
        data["mixed"][w][ratio] = result.energy_per_cell.coefficients

with open("result.json", "w") as f:
    json.dump(data, f)
