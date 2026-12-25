"""Gordon and Kee, Phys. Rev. Research 4, 013205 (2022). Spin-S Kitaev chain, Eq. (7),

    H = K0 Σ_j Sᶻ_{j,A} Sᶻ_{j,B} + K1 Σ_j Sˣ_{j,B} Sˣ_{j+1,A},
where j counts dimers with spins A and B. Expansion in g = K1/K0 about isolated dimers, with
K0 = 1 and integer S. Each dimer conserves W_{j,0} = Σˣ_{j,A} Σˣ_{j,B} = ±1, Eq. (8), where
Σˣ = exp(-iπSˣ). The ground-state energy is found with every W_{j,0} fixed.
"""
import json
from itertools import product
import numpy as np
import glc

def dimer(S, W):
    """States of one dimer with the given W = W_{j,0}.

    The spin axes x and z are exchanged, so W = (-1)^(m_A + m_B) with m the eigenvalues of Sᶻ.
    H0 is then Sˣ Sˣ and K1 couples Sᶻ of neighbouring dimers.
    """
    m = np.arange(-S, S + 1)
    Sz = np.diag(m)
    Sx = np.diag(np.sqrt(S*(S + 1) - m[1:]*m[:-1])/2, 1)
    Sx = Sx + Sx.T
    one = np.eye(len(m))
    parity = (-1.0)**np.add.outer(m, m)
    keep = np.flatnonzero(parity.ravel() == W)

    def restrict(matrix):
        return matrix[np.ix_(keep, keep)].tolist()

    return glc.local_space(restrict(np.kron(Sx, Sx)),
                           {"A": restrict(np.kron(Sz, one)), "B": restrict(np.kron(one, Sz))},
                           physical_spins=2)

data = {}
for S, order in [(1, 6), (2, 8)]:  # the highest orders printed
    data[S] = {}
    for name, W in [("plus", (1, 1)), ("minus", (-1, -1)), ("alternating", (1, -1))]:
        # Two dimers per cell, so that W can alternate.
        cell = glc.unit_cell([2], coordinates="cartesian")
        a, b = cell.add_site([0]), cell.add_site([1])
        model = glc.model(cell, sites={a: dimer(S, W[0]), b: dimer(S, W[1])})
        model.add_product(a, "B", b, "A", [0])
        model.add_product(b, "B", a, "A", [1])
        result = glc.local_product(model, order=order).run()
        data[S][name] = [e/2 for e in result.energy_per_cell.coefficients]  # per dimer

# Check of the field at order 6 for S = 1. Open chains of 2, 3 and 4 dimers with every pattern of W.
# Longer chains add nothing new, because each link must act at least twice.
data["open"] = {}
for n in (2, 3, 4):
    data["open"][n] = []
    for W in product((1, -1), repeat=n):
        cell = glc.unit_cell([n], coordinates="cartesian")
        sites = [cell.add_site([j]) for j in range(n)]
        model = glc.model(cell, sites={site: dimer(1, w) for site, w in zip(sites, W)})
        for a, b in zip(sites, sites[1:]):
            model.add_product(a, "B", b, "A", [0])
        result = glc.local_product(model, order=6).run()
        data["open"][n].append({"W": W, "energy": result.energy_per_cell.coefficients[6]})

with open("result.json", "w") as f:
    json.dump(data, f)
