"""Parrinello, Scirè and Arai, Lett. Nuovo Cimento 6, 138 (1973), Tables II and III.

Antiferromagnet with nearest-neighbour exchange, each bond counted once, p. 139,
    H = -2J Σ_<ab> Sᶻ_a Sᶻ_b + (1 - γ) J Σ_<ab> (S⁺_a S⁺_b + S⁻_a S⁻_b),
where the z axis of each sublattice points along its own magnetization. Turning one sublattice
by π about x gives this from 2J Σ [Sᶻ_a Sᶻ_b + (1 - γ)(Sˣ_a Sˣ_b + Sʸ_a Sʸ_b)].
Ground-state energy and staggered moment through sixth order in 1 - γ about the Néel state.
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
    for j in [0.5, 1, 1.5, 2, 2.5]:
        model = glc.model(cell, spin=j)
        # 2J = 1. In these axes the Néel state has every spin along +z.
        model.add_exchange(glc.neighbours(cell), [[1, 0, 0], [0, -1, 0], [0, 0, -1]])

        # GLC multiplies the transverse exchange by the expansion parameter, 1 - γ.
        calc = glc.ising(model, axes=[[0, 0, 1]], order=6, algorithm="sites", symmetry=True)
        calc.add_observable("moment", glc.spin("z"))
        result = calc.run()
        data[f"{name}_{j}"] = {  # both per spin
            "energy": result.energy.coefficients,
            "moment": result.expectation("moment").coefficients}

with open("result.json", "w") as f:
    json.dump(data, f)
