"""Lobe, Janke and Binder, Eur. Phys. J. B 7, 283 (1999), Table 1.

p-state Potts glass on the d-dimensional hypercubic lattice, Eqs. (1)-(2),
    H = -Σ_<ij> J_ij δ(S_i, S_j),  S_i = 1, ..., p,  J_ij = +J or -J with equal probability.
Table 1 lists the solution K_c² of 1/χ = 0 in powers of 1/(2d), for K = J/kT and χ of Eq. (4).
Through (1/2d)³ only single bonds, squares and six-site rings of the lattice contribute (see compare.py).

1. log Z of a single Potts bond in powers of K. This gives the correlation of its two spins.
2. log Z of the uniform Ising model on the square and simple cubic lattices. This gives the
   number of squares and of six-site rings on the lattice.
"""
import json
import glc
import glc.experimental as ex

data = {"bond": {}, "lattice": {}}
for p in (2, 3, 4, 5, 6, 8):
    model = glc.model()
    # Operators that are 1 in state k and 0 in the others. Their products sum to δ(S_1, S_2).
    states = {str(k): [[int(i == j == k) for i in range(p)] for j in range(p)] for k in range(p)}
    no_energy = [[0]*p]*p
    first, second = model.add_local(no_energy, states), model.add_local(no_energy, states)
    for k in states:
        model.add_product(first, k, second, k, [0], -1)
    # Quadruple precision, so that compare.py can recover the exact fractions.
    result = glc.high_temperature(model, order=12, arithmetic="quad").run()
    data["bond"][p] = [str(c) for c in result.log_partition(per="cell").coefficients_decimal]

for d, vectors in {2: ([1, 0], [0, 1]), 3: ([1, 0, 0], [0, 1, 0], [0, 0, 1])}.items():
    cell = glc.unit_cell(*vectors)
    cell.add_site([0]*d)
    model = glc.model(cell, spin=glc.classical_ising())
    model.add_exchange(glc.neighbours(cell), -1)
    result = ex.renormalized_high_temperature(model, order=6, arithmetic="rational").run()
    data["lattice"][d] = [str(c) for c in result.log_partition().coefficients]

with open("result.json", "w") as f:
    json.dump(data, f)
