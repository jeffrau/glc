"""Kuz'min, Philos. Mag. Lett. 99, 338 (2019), Table 1. Spin-1/2 Heisenberg ferromagnets.

    H = -2J Σ_<ij> S_i·S_j + h Σ_i Sᶻ_i,  h = g μ_B H,  J = 1,
with nearest-neighbour exchange on the simple cubic, body-centred cubic, face-centred cubic and
diamond lattices, Eq. (1). High-temperature series for the second and fourth derivatives of
log Z per spin with respect to h, at h = 0.
"""
import json
import glc

fcc = [[0, 1, 1], [1, 0, 1], [1, 1, 0]]
# The highest order in β. Two or four powers of it belong to the field, so order 11 gives the
# linear susceptibility through (J/kT)⁹ and the cubic one through (J/kT)⁷. The paper goes to
# 14 for both.
lattices = {
    "sc": ([[1, 0, 0], [0, 1, 0], [0, 0, 1]], 11),
    "bcc": ([[-1, 1, 1], [1, -1, 1], [1, 1, -1]], 10),
    "fcc": (fcc, 9),
    "diamond": (fcc, 13),
}
# Abstract graphs reach these orders in seconds. Rational arithmetic gives the integers exactly.
options = dict(algorithm="abstract_graphs", arithmetic="rational")

data = {}
for lattice, (vectors, order) in lattices.items():
    cell = glc.unit_cell(*vectors, coordinates="fractional")
    cell.add_site([0, 0, 0])
    if lattice == "diamond":
        cell.add_site([1/4, 1/4, 1/4])
    model = glc.model(cell, spin=0.5)
    model.add_exchange(glc.neighbours(cell), -2)

    calc = glc.high_temperature(model, order=order, field_order=4, **options)
    calc.add_observable("Sz", glc.spin("z"))
    result = calc.run(threads=8)
    second, fourth = [result.field_derivative("Sz", k).coefficients_text for k in (2, 4)]

    if lattice == "diamond":  # One more order for the second derivative alone.
        calc = glc.high_temperature(model, order=14, **options)
        calc.add_observable("Sz", glc.spin("z"))
        second = calc.run(threads=8).field_derivative("Sz", 2).coefficients_text

    data[lattice] = {"second": second, "fourth": fourth}

with open("result.json", "w") as f:
    json.dump(data, f)
