"""Gonzalez, Bernu, Pierre and Messio, Phys. Rev. B 107, 235151 (2023), Tables V-VIII.

    H = J Σ_<ij> S_i·S_j,  spin 1/2, J = 1,
on the simple cubic, bcc, fcc, pyrochlore and semi-simple cubic lattices. High-temperature
series for ln Z and the uniform susceptibility χ per spin.
"""
import json
import glc

# Primitive vectors, positions of the spins in units of them, and the order.
cubic = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
lattices = {
    "sc":  (cubic, [[0, 0, 0]], 11),
    "bcc": ([[-1, 1, 1], [1, -1, 1], [1, 1, -1]], [[0, 0, 0]], 10),
    "fcc": ([[0, 1, 1], [1, 0, 1], [1, 1, 0]], [[0, 0, 0]], 9),
    "pyrochlore": ([[0, 1/2, 1/2], [1/2, 0, 1/2], [1/2, 1/2, 0]],
                   [[0, 0, 0], [1/2, 0, 0], [0, 1/2, 0], [0, 0, 1/2]], 11),
}
data = {}
for name, (vectors, positions, order) in lattices.items():
    cell = glc.unit_cell(*vectors, coordinates="fractional")
    for r in positions:
        cell.add_site(r)
    model = glc.model(cell, spin=0.5)
    model.add_exchange(glc.neighbours(cell), 1)
    # There are over 100,000 clusters. max_clusters adds a count limit to the workspace budget.
    calc = glc.high_temperature(model, order=order, symmetry=True, arithmetic="rational",
                                limits={"max_clusters": 5_000_000})
    calc.add_observable("Sz", glc.spin("z"))
    result = calc.run(threads=8)
    data[name] = {"log_partition": result.log_partition().coefficients_text,
                  "susceptibility": result.susceptibility("Sz").coefficients_text}

# The semi-simple cubic lattice is the simple cubic one without half of its bonds. Every spin
# has three neighbours. The four spins of a cell are given by their bonds, not by positions.
cell = glc.unit_cell(*cubic)
a, b, c, d = [cell.add_site([0, 0, 0]) for _ in range(4)]
model = glc.model(cell, spin=0.5)
for other in [b, c, d]:
    model.add_exchange(a, other, [0, 0, 0], 1)
model.add_exchange(b, c, [1, 0, 0], 1)
model.add_exchange(c, d, [0, 1, 0], 1)
model.add_exchange(d, b, [0, 0, 1], 1)

limits = {"max_clusters": 12_000_000}
zero_field = glc.high_temperature(model, order=16, limits=limits)
field = glc.high_temperature(model, order=15, limits=limits)
field.add_observable("Sz", glc.spin("z"))
data["ssc"] = {"log_partition": zero_field.run(threads=8).log_partition().coefficients,
               "susceptibility": field.run(threads=8).susceptibility("Sz").coefficients}

with open("result.json", "w") as f:
    json.dump(data, f)
