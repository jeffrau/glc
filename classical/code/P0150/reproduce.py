"""Moore, Jasnow and Wortis, Phys. Rev. Lett. 22, 940 (1969), Table I.

Ising model on the cubic lattices, with energy -J for a parallel pair of neighbours,
    H = -J Σ_<ij> σ_i σ_j,  σ = ±1.
High-temperature series in K = J/kT for the susceptibility and the spin correlations.
"""
import json
import glc
import glc.experimental as ex

# Lattice vectors, and the highest order reached for the correlations.
lattices = {
    "sc_ising": (9, [1, 0, 0], [0, 1, 0], [0, 0, 1]),
    "bcc_ising": (8, [-1, 1, 1], [1, -1, 1], [1, 1, -1]),
    "fcc_ising": (7, [0, 1, 1], [1, 0, 1], [1, 1, 0]),
}
data = {}
for name, (pair_order, *vectors) in lattices.items():
    cell = glc.unit_cell(*vectors)
    cell.add_site([0, 0, 0])
    model = glc.model(cell, spin=glc.classical_ising())
    model.add_exchange(glc.neighbours(cell), -1)

    # The order counts two powers of K that belong to the field,
    # so 14 gives the susceptibility through K^12.
    calc = ex.renormalized_high_temperature(model, order=14, arithmetic="rational")
    calc.add_observable("spin", glc.spin("z"))
    chi = calc.run().susceptibility("spin").coefficients

    # Correlations <σ_0 σ_r> for every r. The paper goes to K^12. There are over 100,000 clusters.
    # max_clusters adds a count limit to the workspace budget.
    calc = glc.high_temperature(model, order=pair_order, symmetry=True,
                                limits={"max_clusters": 4_000_000})
    calc.add_static_structure_factor({"spin": glc.spin("z")})
    pairs = calc.run(threads=8).connected_correlations("spin", "spin")

    data[name] = {"T chi": [str(c) for c in chi[1:]],
                  "correlations": [[r, [c.real for c in series]] for r, series in pairs.items()]}

with open("result.json", "w") as f:
    json.dump(data, f)
