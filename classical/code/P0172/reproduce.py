"""Gibberd, Can. J. Phys. 48, 307 (1970), Eqs. [8]-[10].

Ising model on the cristobalite lattice of corner-sharing tetrahedra (six neighbours),
also known as the pyrochlore lattice,
    H = -J Σ_<ij> s_i s_j,  s = ±1.
High-temperature series in K = J/kT for ln Z per site, through K^12. The paper goes to K^19.
"""
import json
import glc
import glc.experimental as ex

cell = glc.unit_cell([0, 2, 2], [2, 0, 2], [2, 2, 0])
for position in ([0, 0, 0], [0, 1, 1], [1, 0, 1], [1, 1, 0]):
    cell.add_site(position)
model = glc.model(cell, spin=glc.classical_ising())
model.add_exchange(glc.neighbours(cell), -1)

calc = ex.renormalized_high_temperature(model, order=12, arithmetic="rational")
ln_Z = calc.run(threads=8).log_partition().coefficients

with open("result.json", "w") as f:
    json.dump({"ln Z": [str(c) for c in ln_Z]}, f)
