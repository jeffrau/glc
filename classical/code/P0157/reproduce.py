"""Ferer and Velgakis, Phys. Rev. B 27, 314 (1983), Table I.

Classical planar models on the triangular lattice,
    H = -J Σ_<ij> (Sˣ_i Sˣ_j + Sʸ_i Sʸ_j),  K = J/kT.
The plane rotator has two spin components and the XY model has three.
The spins here have length one. The paper uses length √D (see compare.py).
"""
import json
from math import sqrt
import glc
import glc.experimental as ex

exchange = {
    "tri_rot": (2, -1),
    "tri_xy": (3, [[-1, 0, 0], [0, -1, 0], [0, 0, 0]]),
}
data = {}
for name, (components, J) in exchange.items():
    cell = glc.unit_cell([1, 0], [1/2, sqrt(3)/2])
    cell.add_site([0, 0])
    model = glc.model(cell, spin=glc.classical_spin(components))
    model.add_exchange(glc.neighbours(cell), J)

    # The order counts two powers of 1/T that belong to the field,
    # so 14 gives the susceptibility through K¹².
    calc = ex.renormalized_high_temperature(model, order=14, arithmetic="rational")
    calc.add_observable("Sx", glc.spin("x"))
    chi = calc.run().susceptibility("Sx").coefficients

    # Correlations <Sˣ_0 Sˣ_r> for every r, through K⁹. The paper goes to K¹². There are over 100,000
    # clusters. max_clusters adds a count limit to the workspace budget.
    calc = glc.high_temperature(model, order=9, symmetry=True,
                                limits={"max_clusters": 4_000_000})
    calc.add_static_structure_factor({"Sx": glc.spin("x")})
    pairs = calc.run(threads=8).connected_correlations("Sx", "Sx")

    data[name] = {"T chi": [str(c) for c in chi[1:]],
                  "correlations": [[r, [c.real for c in series]] for r, series in pairs.items()]}

with open("result.json", "w") as f:
    json.dump(data, f)
