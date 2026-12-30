"""Butera and Comi, Phys. Rev. B 52, 6185 (1995), the series printed for N = 3.

Classical Heisenberg model on the simple cubic and body-centred cubic lattices,
    H = -Σ_<ij> S_i·S_j,  |S| = 1.
The series are in powers of β = 1/kT.
"""
import json
import glc
import glc.experimental as ex

# Lattice vectors, and the highest order reached for the correlations.
lattices = {
    "sc_heis": (8, [1, 0, 0], [0, 1, 0], [0, 0, 1]),
    "bcc_heis": (7, [-1, 1, 1], [1, -1, 1], [1, 1, -1]),
}
data = {}
for name, (pair_order, *vectors) in lattices.items():
    cell = glc.unit_cell(*vectors)
    cell.add_site([0, 0, 0])
    model = glc.model(cell, spin=glc.classical_heisenberg())
    model.add_exchange(glc.neighbours(cell), -1)

    # The order counts two powers of β that belong to the field,
    # so 19 gives the susceptibility through β^17. The paper goes to β^19.
    calc = ex.renormalized_high_temperature(model, order=19, arithmetic="rational")
    calc.add_observable("Sx", glc.spin("x"))
    chi = calc.run(threads=8).susceptibility("Sx").coefficients

    # Correlations <Sˣ_0 Sˣ_r> for every r. The paper goes to β^19. There are over 100,000 clusters.
    # max_clusters adds a count limit to the workspace budget.
    calc = glc.high_temperature(model, order=pair_order, symmetry=True,
                                limits={"max_clusters": 4_000_000})
    calc.add_static_structure_factor({"Sx": glc.spin("x")})
    pairs = calc.run(threads=8).connected_correlations("Sx", "Sx")

    data[name] = {"T chi": [str(c) for c in chi[1:]],
                  "correlations": [[r, [c.real for c in series]] for r, series in pairs.items()]}

with open("result.json", "w") as f:
    json.dump(data, f)
