"""Rauchwarger, Jafarey and Wang, Phys. Rev. B 19, 2712 (1979). Pr3+ ions (J = 4) in a cubic crystal
field, restricted to the singlet ground state and the triplet at energy Δ, Eqs. (2)-(6),

    H = Σ_i V_i - Σ_ij J_ij J_i·J_j,
where the sum over i and j counts each pair twice. The crystal field is treated exactly at each
temperature and the series is in powers of the exchange. Δ and the Boltzmann constant are 1.

In Eqs. (30)-(38) every order of the susceptibility is a sum of functions of βΔ times lattice sums.
The functions are the same for every arrangement of the ions. Four small clusters, in which all ions
are equivalent, have different lattice sums and determine all of them.
"""
import json
import numpy as np
import glc

# J^z and J^+ between the four states, first in the basis J^z = 4, 3, ..., -4
m = np.arange(4, -5, -1)
Jz = np.diag(m)
Jp = np.diag(np.sqrt(20 - m[1:]*(m[1:] + 1)), 1)
singlet = np.sqrt([5/24, 0, 0, 0, 7/12, 0, 0, 0, 5/24])
triplet0 = np.sqrt([1/2, 0, 0, 0, 0, 0, 0, 0, 1/2])*np.sign(m + 0.5)
triplet1 = np.sqrt([0, 0, 0, 7/8, 0, 0, 0, 1/8, 0])
states = np.array([singlet, triplet0, triplet1, triplet1[::-1]]).T
Jz, Jp = states.T @ Jz @ states, states.T @ Jp @ states
crystal_field = np.diag([0, 1, 1, 1])

def cluster(bonds, transverse=1):
    model = glc.model()
    ions = [model.add_local(crystal_field, {"Jz": Jz, "J+": Jp, "J-": Jp.T}, physical_spins=1)
            for _ in range(1 + max(max(bond) for bond in bonds))]
    for i, j in bonds:
        # J_ij = 1 on the bonds, and each pair counts twice.
        model.add_product(ions[i], "Jz", ions[j], "Jz", [0], -2)
        if transverse:
            model.add_product(ions[i], "J+", ions[j], "J-", [0], -1)
            model.add_product(ions[i], "J-", ions[j], "J+", [0], -1)
    calc = glc.experimental.strong_coupling(model, order=4 if transverse else 3, betas=data["beta"])
    calc.add_observable("Jz", glc.onsite([Jz]*len(ions)))
    return calc.run(threads=8).susceptibility("Jz", per="site").coefficients

data = {"beta": [1.5, 2, 3, 3.5, 4, 4.5, 5, 6, 8, 9, 10]}     # the values of βΔ in Table II
data["clusters"] = {"pair": [(0, 1)],
                    "triangle": [(0, 1), (1, 2), (0, 2)],
                    "square": [(0, 1), (1, 2), (2, 3), (0, 3)],
                    "tetrahedron": [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]}
data["χ"] = {name: cluster(bonds) for name, bonds in data["clusters"].items()}
data["χ, Jz Jz only"] = cluster(data["clusters"]["pair"], transverse=0)

with open("result.json", "w") as f:
    json.dump(data, f)
