"""Van Dyke and Camp, Phys. Rev. B 9, 3121 (1974), Table I.

Ising model with spin S on four lattices, Eqs. (1.1) and (2.1),
    H = -(J/S²) Σ_<ij> Sᶻ_i Sᶻ_j,  K = J/(S² kT),
with each bond counted once, as in Eq. (1.1). High-temperature series through K⁸ for
Σ_r <Sᶻ_0 Sᶻ_r>, which is proportional to kT times the susceptibility. The paper covers
every S. The spins here are S = 1/2, 1 and 3/2.
"""
import json
from math import sqrt
import glc

lattices = {
    "tri": [[1, 0], [1/2, sqrt(3)/2]],
    "sc":  [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
    "bcc": [[-1, 1, 1], [1, -1, 1], [1, 1, -1]],
    "fcc": [[0, 1, 1], [1, 0, 1], [1, 1, 0]],
}
data = {}
for lattice, vectors in lattices.items():
    cell = glc.unit_cell(*vectors)
    cell.add_site([0]*len(vectors))
    for twice_S in (1, 2, 3):
        model = glc.model(cell, spin=twice_S/2)
        # Energies in units of J/S².
        model.add_exchange(glc.neighbours(cell), [[0, 0, 0], [0, 0, 0], [0, 0, -1]])
        calc = glc.high_temperature(model, order=8, algorithm="abstract_graphs",
                                    arithmetic="rational")
        calc.add_static_structure_factor({"Sz": glc.spin("z")})
        total = calc.run(threads=8).variance("Sz")  # the sum over all r
        data[f"{lattice}{twice_S}"] = [str(c) for c in total.coefficients]

with open("result.json", "w") as f:
    json.dump(data, f)
