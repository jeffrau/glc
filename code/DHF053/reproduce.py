"""Nemec, Foltin and Schmidt, Phys. Rev. B 86, 174425 (2012). Shastry-Sutherland model.

Spin-1/2 dimers on the lattice of orthogonal dimers, in a magnetic field B,
    H = J Σ_dimers S_i·S_j + J′ Σ_<ij> S_i·S_j - B Σ_i Sᶻ_i,
expanded in x = J′/J about decoupled dimers, with J = 1. The paper calls a dimer in the
state |↑↑> a triplon. Energy and hopping of one triplon, and the interaction of two.
"""
import json
import glc

# A vertical dimer centred at (0, 0) and a horizontal one at (1, 0).
cell = glc.unit_cell([1, 1], [-1, 1])
vertical = [cell.add_site([0, -1/2]), cell.add_site([0, 1/2])]
horizontal = [cell.add_site([1/2, 0]), cell.add_site([3/2, 0])]

# The field makes |↑↑> the lowest excitation of a dimer, and so the only one kept. H conserves
# Σ Sᶻ, so the field just lowers the energy of every triplon by 1/4.
model = glc.model(cell, spin=0.5, field=[0, 0, 1/4])
for dimer in (vertical, horizontal):
    model.add_exchange(*dimer, [0, 0], 1)
model.add_exchange(glc.neighbours(cell), 1)  # J′, between spins 1/√2 apart

def expansion(order):
    # Exchange inside a dimer is the unperturbed part. The rest is multiplied by x.
    return glc.local_product(model, blocks=[vertical, horizontal], order=order,
                             algorithm="abstract_graphs")

calc = expansion(17)
calc.add_excitations()
hopping = calc.run(threads=8).hopping

calc = expansion(15)
calc.add_two_particle()
interaction = calc.run(threads=8).two_particle.interaction

def real(series):
    return [c.real for c in series]

# "hopping" has the cells between dimers of the same kind. "pairs" has the dimers a and b of a
# pair (0 vertical, 1 horizontal), the cells from a to b, and the interaction if neither moves.
data = {"hopping": [[cells, real(series)] for (a, b, cells), series in hopping.items() if a == b],
        "pairs": [[*pair, real(series)] for (pair, after, shift), series in interaction.items()
                  if pair == after and not any(shift)]}
with open("result.json", "w") as f:
    json.dump(data, f)
