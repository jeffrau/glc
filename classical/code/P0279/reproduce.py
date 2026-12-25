"""Houghton, Khurana and Seco, Phys. Rev. B 34, 1700 (1986), Eq. (B1), Fig. 2 and Table I.

Ising model in random fields on the hypercubic lattice in d dimensions, Eq. (1.1),
    H = -(J̃/z) Σ_<ij> S_i S_j - Σ_i h_i S_i,  S_i = ±1,  z = 2d.
The susceptibility is expanded in βJ̃ at fixed βh_i, here through (βJ̃)². The paper gives
diagrams through (βJ̃)⁷.

For J̃ = 0 a spin in the field h_i has magnetization m = tanh(βh_i) and points up with
probability (1+m)/2. A site with p states S = 1 and q states S = -1, all at the same energy,
has m = (p-q)/(p+q). This puts the field into the starting point of the expansion without
any approximation. Through second order the clusters are a bond and a chain of two bonds.
GLC computes both for m = 0, ±1/3 and ±1/2 on every spin. compare.py averages over the fields.
"""
import json
from itertools import product
import numpy as np
import glc

data = []
for n in (2, 3):  # spins in the chain
    for states in product([(1, 1), (2, 1), (1, 2), (3, 1), (1, 3)], repeat=n):  # (p, q) of each spin
        model = glc.model()
        spins = [model.add_local(np.zeros((p+q, p+q)).tolist(), {"S": np.diag(p*[1] + q*[-1]).tolist()})
                 for p, q in states]
        for i in range(n-1):
            model.add_product(spins[i], "S", spins[i+1], "S", [0], -1)

        # The order counts two powers of β that belong to the uniform field, so 4 gives (βJ̃)².
        calc = glc.high_temperature(model, order=4)
        calc.add_observable("S", glc.components([glc.operator(spin, "S") for spin in spins]))
        chi = calc.run().susceptibility("S", per="cell").coefficients
        data.append([states, chi[1:]])  # k_B T χ of the whole chain

with open("result.json", "w") as f:
    json.dump(data, f)
