"""Isotropic spin-half quantum compass model. K=β with J=1."""
import json
import glc

data = {}
for name, order, weights in [("square",12,[1,-1]), ("cubic",10,[-1,-1,2])]:
    dim = len(weights)
    axes = [[int(i==j) for i in range(dim)] for j in range(dim)]
    cell = glc.unit_cell(*axes)
    site = cell.add_site([0]*dim)
    model = glc.model(cell, spin=.5)
    bonds, energies, tensors = [], [], []
    for k, step in enumerate(axes):
        bond = cell.bond(site,site,step)
        J = [[0]*3 for _ in range(3)]
        J[k][k] = 4  # Each Pauli matrix is twice the spin operator.
        bonds.append(bond)
        energies.append(model.add_exchange(bond,J))
        tensors.append([[weights[k]*v for v in row] for row in J])

    # Cubic graphs exceed the default count. Square order twelve needs
    # 3 GiB per worker for dense response blocks.
    limits = dict(max_clusters=500_000, max_local_workspace_bytes=18 << 30)
    calc = glc.high_temperature(model, order=order, symmetry=True, limits=limits)
    calc.add_expectation("x", glc.bond_energy(energies[0]))
    calc.add_susceptibility("x")
    r = calc.run(threads=6)
    data[name] = dict(logZ=r.log_partition().coefficients, chi_x=r.susceptibility("x").coefficients)

    # D does not commute with H. Its equal-time variance needs a separate insertion.
    D = glc.bond_operator(bonds, tensors=tensors)
    calc = glc.high_temperature(model, order=6, limits=dict(max_clusters=1_500_000))
    calc.add_static_structure_factor({"D": D}, momenta=[[0]*dim])
    data[name]["Q"] = calc.run(threads=4).variance("D").coefficients

with open("result.json", "w") as f:
    json.dump(data, f, allow_nan=False)
