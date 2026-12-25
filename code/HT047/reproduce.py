"""Betts and Grundke, Can. J. Phys. 58, 1651 (1980). Spin-1/2 XY model on the sc and bcc lattices.

    H = -(J/2) Σ_<ij> (σˣ_i σˣ_j + σʸ_i σʸ_j) = -2J Σ_<ij> (Sˣ_i Sˣ_j + Sʸ_i Sʸ_j),  J = 1.
High-temperature series in K = βJ for the equal-time correlations <σˣ_0 σˣ_r> at every r,
through K⁷ (sc) and K⁶ (bcc), and for the energy per spin through K⁹. The paper goes to K⁹.
"""
import json
import glc

# Primitive vectors, and the order of the correlations. For bcc the cube has edge 2.
lattices = {
    "sc": ([[1, 0, 0], [0, 1, 0], [0, 0, 1]], 7),
    "bcc": ([[-1, 1, 1], [1, -1, 1], [1, 1, -1]], 6),
}
data = {}
for name, (vectors, order) in lattices.items():
    cell = glc.unit_cell(*vectors)
    cell.add_site([0, 0, 0])
    model = glc.model(cell, spin=0.5)
    model.add_exchange(glc.neighbours(cell), [[-2, 0, 0], [0, -2, 0], [0, 0, 0]])

    # Both calculations have more than the default limit of 100,000 clusters.
    calc = glc.high_temperature(model, order=order, limits={"max_clusters": 8_000_000})
    calc.add_static_structure_factor({"sigma_x": glc.spin([2, 0, 0])})
    correlations = calc.run(threads=8).connected_correlations("sigma_x", "sigma_x")

    # Order 10 in ln Z gives the energy through K⁹.
    calc = glc.high_temperature(model, order=10, arithmetic="rational", symmetry=True,
                                limits={"max_clusters": 2_000_000})
    energy = calc.run(threads=8).energy

    data[name] = {"correlations": [[r, [c.real for c in series]] for r, series in correlations.items()],
                  "energy": energy.coefficients_text}

with open("result.json", "w") as f:
    json.dump(data, f)
