"""Chan, Guttmann, Nickel and Perk, J. Stat. Phys. 145, 549 (2011), arXiv:1012.5272.
High-temperature susceptibility series in the files added to the arXiv source (Ref. 43).

Ising model on the triangular and honeycomb lattices,
    H = -J Σ_<ij> σ_i σ_j,  σ = ±1.
The series here are in powers of K = J/kT.
"""
import json
from math import sqrt
import glc
import glc.experimental as ex

# The order counts two powers of 1/T that belong to the field, so 18 and 19 give the
# susceptibility through K^16 and K^17. The files go to 638 and 319.
lattices = {
    "hon_ising": (18, [[3/2, sqrt(3)/2], [3/2, -sqrt(3)/2]], [[0, 0], [1, 0]]),
    "tri_ising": (19, [[1, 0], [1/2, sqrt(3)/2]], [[0, 0]]),
}
data = {}
for name, (order, vectors, sites) in lattices.items():
    cell = glc.unit_cell(*vectors)
    for position in sites:
        cell.add_site(position)
    model = glc.model(cell, spin=glc.classical_ising())
    model.add_exchange(glc.neighbours(cell), -1)

    # The triangular lattice needs 1,467,682 graphs. The default limit is 100,000.
    calc = ex.renormalized_high_temperature(model, order=order, arithmetic="rational",
                                            limits={"max_clusters": 2_000_000})
    calc.add_observable("spin", glc.spin("z"))
    chi = calc.run(threads=8).susceptibility("spin").coefficients
    data[name] = [str(c) for c in chi[1:]]  # T χ

with open("result.json", "w") as f:
    json.dump(data, f)
