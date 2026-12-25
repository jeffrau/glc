"""Bullock, Phys. Rev. 137, A1877 (1965), Tables I-III. Ground state of the antiferromagnet
    H = 2J Σ_<jk> [Sᶻ_j Sᶻ_k + (β/2)(S⁺_j S⁻_k + S⁻_j S⁺_k)],  Eq. (1),
for spins 1/2 to 5/2 on the chain, square, simple cubic and body-centred cubic lattices,
expanded in β about the Néel state to order β⁴. Energy, sublattice magnetization and
longitudinal nearest-neighbour correlation, per spin.

Here 2J = 1. The spins of one sublattice are rotated by π about x, which makes the Néel state
a ferromagnet with one site per cell. Sʸ and Sᶻ change sign there.
"""
import json
import glc

lattices = {
    "chain": glc.unit_cell([1]),
    "square": glc.unit_cell([1, 0], [0, 1]),
    "sc": glc.unit_cell([1, 0, 0], [0, 1, 0], [0, 0, 1]),
    "bcc": glc.unit_cell([-1, 1, 1], [1, -1, 1], [1, 1, -1]),
}
data = {}
for lattice, cell in lattices.items():
    cell.add_site([0]*len(cell.lattice))
    bonds = glc.neighbours(cell)
    probes = {
        "moment": glc.spin("z"),
        # Σ Sᶻ_j Sᶻ_k over the bonds, before the rotation.
        "zz": glc.bond_operator(bonds, [[0, 0, 0], [0, 0, 0], [0, 0, -1]]),
    }
    for S in [0.5, 1, 1.5, 2, 2.5]:
        model = glc.model(cell, spin=S)
        model.add_exchange(bonds, [[1, 0, 0], [0, -1, 0], [0, 0, -1]])
        row = {}
        for name, probe in probes.items():  # one observable in each calculation
            calc = glc.ising(model, axes=[[0, 0, 1]], order=4, algorithm="sites")
            calc.add_observable(name, probe)
            result = calc.run()
            row[name] = result.expectation(name).coefficients
        row["energy"] = result.energy.coefficients
        data[f"{lattice}_{S}"] = row

with open("result.json", "w") as f:
    json.dump(data, f)
