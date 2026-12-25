"""Wojtowicz and Joseph, Phys. Rev. 135, A1314 (1964). First- and second-neighbour exchange.

    H = -2 J1 Σ_<ij> S_i·S_j - 2 J2 Σ_<<ij>> S_i·S_j,  spin 1/2,  Eq. (1),
on the fcc, bcc, simple cubic and hexagonal close-packed lattices. High-temperature series
for the uniform susceptibility, exact through fourth order in the two exchanges.
"""
import json
from math import sqrt
import glc

cells = {
    "fcc": glc.unit_cell([0, 1, 1], [1, 0, 1], [1, 1, 0]),
    "bcc": glc.unit_cell([-1, 1, 1], [1, -1, 1], [1, 1, -1]),
    "sc": glc.unit_cell([1, 0, 0], [0, 1, 0], [0, 0, 1]),
    # Ideal close packing. The 12 first neighbours are at distance 1 and the 6 second at √2.
    "hcp": glc.unit_cell([1, 0, 0], [1/2, sqrt(3)/2, 0], [0, 0, sqrt(8/3)],
                         coordinates="fractional"),
}

data = {}
for lattice, cell in cells.items():
    cell.add_site([0, 0, 0])
    if lattice == "hcp":
        cell.add_site([1/3, 1/3, 1/2])
    data[lattice] = []
    # With J1 = 1 the coefficients are polynomials in J2 of degree four at most.
    for J2 in (0, 1, -1, 2, 3):
        model = glc.model(cell, spin=0.5)
        model.add_exchange(glc.neighbours(cell), -2)
        if J2:
            model.add_exchange(glc.neighbours(cell, shell=2), -2*J2)
        # The order counts two powers of β that belong to the field: 6 gives Tχ through β⁴.
        calc = glc.high_temperature(model, order=6, algorithm="abstract_graphs",
                                    arithmetic="rational")
        calc.add_observable("Sz", glc.spin("z"))
        data[lattice].append([J2, calc.run().susceptibility("Sz").coefficients_text])

with open("result.json", "w") as f:
    json.dump(data, f)
