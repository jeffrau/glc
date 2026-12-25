"""Arai and Goodman, Phys. Rev. 155, 514 (1967), Tables I to III.

Antiferromagnet with spin j_A on one sublattice and j_B on the other, Eq. (5.1),
    H = 2J Σ_<hk> [Sᶻ_h Sᶻ_k + (1 - γ)(Sˣ_h Sˣ_k + Sʸ_h Sʸ_k)],  each bond counted once.
Ground-state energy and staggered moment through fourth order in 1 - γ about the Néel state,
on the chain and the square, simple cubic and body-centred cubic lattices. Here 2J = 1.
"""
import json
import glc

# Lattice vectors of the two-sublattice cell and the position of B. A is at the origin.
lattices = {
    "chain": ([[2]], [1]),
    "square": ([[1, 1], [1, -1]], [1, 0]),
    "sc": ([[1, 1, 0], [1, 0, 1], [0, 1, 1]], [1, 0, 0]),
    "bcc": ([[2, 0, 0], [0, 2, 0], [0, 0, 2]], [1, 1, 1]),
}
spins = [0.5, 1, 1.5, 2, 2.5]

data = {}
for name, (vectors, position) in lattices.items():
    cell = glc.unit_cell(*vectors)
    A = cell.add_site([0]*len(position))
    B = cell.add_site(position)
    for i, jA in enumerate(spins):
        for jB in spins[i:]:
            model = glc.model(cell, sites={A: glc.spin_site(jA), B: glc.spin_site(jB)})
            model.add_exchange(glc.neighbours(cell), 1)

            # GLC multiplies the transverse exchange by the expansion parameter, 1 - γ.
            calc = glc.ising(model, axes=[[0, 0, 1], [0, 0, -1]], order=4,
                             algorithm="sites", symmetry=True)
            calc.add_observable("staggered", glc.spin("z", weights=[1, -1]))
            result = calc.run()
            data[f"{name}_{jA}_{jB}"] = {  # both per spin
                "energy": result.energy.coefficients,
                "moment": result.expectation("staggered").coefficients}

with open("result.json", "w") as f:
    json.dump(data, f)
