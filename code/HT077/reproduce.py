"""Oitmaa and Hamer, Phys. Rev. B 83, 094437 (2011), Tables I and III. Quantum compass model.

With Pauli matrices σ, on the square and simple cubic lattices, Eq. (1),
    H = Σ_α J_α Σ_<ij>∥α σᵅ_i σᵅ_j,  α = x, y (square) or x, y, z (cubic),
so each spin component couples only along its own bond direction. Isotropic case, J_α = 1.
High-temperature series for log Z, for the response of the energy E_x of the x bonds, and for the
variance of the order parameter D, Eqs. (6) and (7),
    D = E_x - E_y (square),    D = 2 E_z - E_x - E_y (cubic).
"""
import json
import numpy as np
import glc

data = {}
for lattice, order, weights in [("square", 12, [1, -1]), ("cubic", 10, [-1, -1, 2])]:
    d = len(weights)
    vectors = np.eye(d, dtype=int).tolist()
    cell = glc.unit_cell(*vectors)
    site = cell.add_site([0]*d)
    model = glc.model(cell, spin=0.5)

    bonds = [cell.bond(site, site, v) for v in vectors]
    # σᵅσᵅ = 4 SᵅSᵅ on the bonds along direction α.
    exchange = [4*np.diag(np.eye(3)[a]) for a in range(d)]
    E = [model.add_exchange(bond, J.tolist()) for bond, J in zip(bonds, exchange)]

    # log Z per site, and χ_xx = ∂<E_x>/∂s per site for H - s E_x. Limits: the cubic lattice has
    # more than the default 100,000 clusters. Order 12 on the square lattice needs 3 GiB for each
    # of six threads. The default total is 8 GiB.
    calc = glc.high_temperature(model, order=order, symmetry=True,
                                limits={"max_clusters": 500_000,
                                        "max_local_workspace_bytes": 18 * 2**30})
    calc.add_expectation("x", glc.bond_energy(E[0]))
    calc.add_susceptibility("x")
    result = calc.run(threads=6)
    data[lattice] = {"logZ": result.log_partition().coefficients,
                     "chi_x": result.susceptibility("x").coefficients}

    # <D²> - <D>² per site. This is a separate calculation because D does not commute with H.
    # The cubic lattice again needs more than the default number of clusters.
    D = glc.bond_operator(bonds, tensors=[(w*J).tolist() for w, J in zip(weights, exchange)])
    if lattice == "square":
        # A quarter turn interchanges the two bond energies and reverses D.
        calc = glc.high_temperature(model, order=8, symmetry={"enabled": True, "action": "spin_space"},
                                    limits={"max_clusters": 10_000_000,
                                            "max_local_workspace_bytes": 16*2**30})
    else:
        calc = glc.high_temperature(model, order=6, limits={"max_clusters": 1_500_000})
    calc.add_static_structure_factor({"D": D}, momenta=[[0]*d])
    data[lattice]["Q"] = calc.run(threads=12 if lattice == "square" else 8).variance("D").coefficients

with open("result.json", "w") as f:
    json.dump(data, f)
