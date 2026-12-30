"""Davis, Phys. Rev. 120, 789 (1960). Ground state of the antiferromagnet
    H = 2J Σ_<jk> [Rᶻ_j Sᶻ_k + (1-a)(Rˣ_j Sˣ_k + Rʸ_j Sʸ_k)],  Eq. (1),
for spins 1/2 to 5/2 on the chain, square, simple cubic and body-centred cubic lattices.
R and S are the spins of the two sublattices and z is the number of neighbours.

The unperturbed Hamiltonian is the molecular field of the Néel state, 2J z S per spin,
Eq. (41a). Everything else is the perturbation. The energy per spin through seventh order is
calculated for x = 1 - a = 1, 2 and 3. In these orders it contains only x², x⁴ and x⁶, so
three values fix it.

Here 2J = 1. The spins of one sublattice are rotated by π about x, which makes the Néel state
a ferromagnet with one site per cell. Sʸ and Sᶻ change sign there.
"""
import json
import glc

lattices = {
    "chain": (2, glc.unit_cell([1])),
    "square": (4, glc.unit_cell([1, 0], [0, 1])),
    "sc": (6, glc.unit_cell([1, 0, 0], [0, 1, 0], [0, 0, 1])),
    "bcc": (8, glc.unit_cell([-1, 1, 1], [1, -1, 1], [1, 1, -1])),
}
data = {}
for lattice, (z, cell) in lattices.items():
    cell.add_site([0]*len(cell.lattice))
    for S in [0.5, 1, 1.5, 2, 2.5]:
        energies = []
        for x in [1, 2, 3]:
            model = glc.model(cell, spin=S)
            model.add_exchange(glc.neighbours(cell), [[x, 0, 0], [0, -x, 0], [0, 0, -1]])
            calc = glc.high_field(model, reference_fields=[[0, 0, z*S]], order=7,
                                  algorithm="abstract_graphs",
                                  limits={"max_clusters": 2_000_000})  # explicit count cap
            energies.append(calc.run(threads=8).energy.coefficients)
        data[f"{lattice}_{S}"] = energies

with open("result.json", "w") as f:
    json.dump(data, f)
