"""Parrinello and Arai, Phys. Rev. B 10, 265 (1974), Tables I to III.

Antiferromagnet with nearest-neighbour exchange, each bond counted once, Eq. (2.1),
    H = -2J Σ_<ab> Sᶻ_a Sᶻ_b + (1 - γ) J Σ_<ab> (S⁺_a S⁺_b + S⁻_a S⁻_b),
where the z axis of each sublattice points along its own magnetization. Turning one sublattice
by π about x gives this from 2J Σ [Sᶻ_a Sᶻ_b + (1 - γ)(Sˣ_a Sˣ_b + Sʸ_a Sʸ_b)].
Ground-state energy, staggered moment and nearest-neighbour <Sᶻ_a Sᶻ_b> through sixth order
in 1 - γ about the Néel state. The paper's infinite sums are built from these in compare.py.
"""
import json
import glc

lattices = {
    "chain": [[1]],
    "square": [[1, 0], [0, 1]],
    "sc": [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
    "bcc": [[-1, 1, 1], [1, -1, 1], [1, 1, -1]],
}

data = {}
for name, vectors in lattices.items():
    cell = glc.unit_cell(*vectors)
    cell.add_site([0]*len(vectors))
    bonds = glc.neighbours(cell)
    # In fixed axes neighbouring spins are opposite, hence the minus sign.
    observables = {"moment": glc.spin("z"),
                   "bond": glc.bond_operator(bonds, [[0, 0, 0], [0, 0, 0], [0, 0, -1]])}
    for j in [0.5, 1, 1.5, 2, 2.5]:
        model = glc.model(cell, spin=j)
        # 2J = 1. In these axes the Néel state has every spin along +z.
        model.add_exchange(bonds, [[1, 0, 0], [0, -1, 0], [0, 0, -1]])

        series = {}  # all per spin
        for quantity, operator in observables.items():
            # GLC multiplies the transverse exchange by the expansion parameter, 1 - γ.
            calc = glc.ising(model, axes=[[0, 0, 1]], order=6, algorithm="sites", symmetry=True)
            calc.add_observable(quantity, operator)
            result = calc.run()
            series[quantity] = result.expectation(quantity).coefficients
        series["energy"] = result.energy.coefficients
        data[f"{name}_{j}"] = series

with open("result.json", "w") as f:
    json.dump(data, f)
