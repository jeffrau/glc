"""Butera and Comi, Phys. Rev. B 62, 14837 (2000), Section II.

Ising model on the simple cubic and body-centred cubic lattices, Eq. (1),
    H = -(J/2) Σ_<x,x'> s(x) s(x'),  s = ±1,  β = J/kT.
The sum counts each bond twice, so a bond has energy -J s(x) s(x').
High-temperature series in β for the susceptibility and the spin correlations.
"""
import json
import glc
import glc.experimental as ex

# Lattice vectors, and the highest order reached for the correlations.
lattices = {
    "sc_ising": (9, [1, 0, 0], [0, 1, 0], [0, 0, 1]),
    "bcc_ising": (8, [-1, 1, 1], [1, -1, 1], [1, 1, -1]),
}
data = {}
for name, (pair_order, *vectors) in lattices.items():
    cell = glc.unit_cell(*vectors)
    cell.add_site([0, 0, 0])
    model = glc.model(cell, spin=glc.classical_ising())
    model.add_exchange(glc.neighbours(cell), -1)

    # The order counts two powers of β that belong to the field,
    # so 23 gives the susceptibility through β^21. The paper goes to β^23.
    # Both calculations have more than the default limit of 100,000 clusters.
    calc = ex.renormalized_high_temperature(model, order=23, arithmetic="rational",
                                            limits={"max_clusters": 2_000_000})
    calc.add_observable("spin", glc.spin("z"))
    chi = calc.run(threads=8).susceptibility("spin").coefficients

    # Correlations <s(0) s(x)> for every x. The paper goes to β^23.
    calc = glc.high_temperature(model, order=pair_order, symmetry=True,
                                limits={"max_clusters": 4_000_000})
    calc.add_static_structure_factor({"spin": glc.spin("z")})
    pairs = calc.run(threads=8).connected_correlations("spin", "spin")

    data[name] = {"T chi": [str(c) for c in chi[1:]],
                  "correlations": [[r, [c.real for c in series]] for r, series in pairs.items()]}

with open("result.json", "w") as f:
    json.dump(data, f)
