"""Oitmaa, Phys. Rev. B 92, 020405(R) (2015), Table II. Heisenberg-Kitaev model.

Spin 1/2 on the honeycomb lattice, Eq. (1), with J = 1 - α and K = -α,
    H = J Σ_<ij> S_i·S_j + 2K Σ_<ij> S^γ_i S^γ_j,
where γ = x, y or z labels the three bond directions. Ground-state energy per spin of the Néel
state along z, in powers of λ. The SᶻSᶻ terms are unperturbed and λ multiplies the rest.
"""
import json
from math import sqrt
import numpy as np
import glc

cell = glc.unit_cell([1, 0], [1/2, sqrt(3)/2])
A = cell.add_site([0, 0])
B = cell.add_site([1/2, sqrt(3)/6])

data = {}
# Flipping a chain of n spins joined by x and y bonds costs J + n(J + 2K)/2, Eq. (7). At α = 0.38
# this is 0.62 - 0.07n, negative from n = 9. Order 10 reaches ten flipped spins, and GLC stops
# when a reachable state lies below the reference state. The table goes to order 14 there too.
for alpha, order in [(0.30, 14), (0.35, 14), (0.38, 8)]:
    J, K = 1 - alpha, -alpha
    model = glc.model(cell, spin=0.5)
    # The three bonds of an A site, for γ = x, y and z. The shift is the cell of the B site.
    for gamma, shift in enumerate([[-1, 0], [0, -1], [0, 0]]):
        exchange = J*np.eye(3)
        exchange[gamma, gamma] += 2*K
        model.add_exchange(A, B, shift, exchange.tolist())

    # Order 14 has 275,341 clusters, above the default limit of 100,000.
    calc = glc.ising(model, axes=[[0, 0, 1], [0, 0, -1]], order=order, algorithm="sites",
                     symmetry=True, limits={"max_clusters": 300_000})
    data[alpha] = calc.run(threads=8).energy.coefficients

with open("result.json", "w") as f:
    json.dump(data, f)
