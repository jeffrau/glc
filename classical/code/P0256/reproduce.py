"""Meurice and Ordaz, hep-lat/9409021 (1994), Section 5, text above Eq. (5.1).

Ising model on the hypercubic lattice in D dimensions,
    H = -Σ_<xy> σ_x σ_y,  σ = ±1, nearest neighbours.
High-temperature series in β for the susceptibility per site, in D = 1, 2, 3 and 4.
"""
import json
import glc
import glc.experimental as ex

# The cell has three dimensions. A bond of seven steps along x stands for the fourth. Two sites
# of the four-dimensional lattice then coincide only if they are at least eight bonds apart,
# which makes no difference through β⁴.
cell = glc.unit_cell([1, 0, 0], [0, 1, 0], [0, 0, 1])
site = cell.add_site([0, 0, 0])
directions = [[1, 0, 0], [0, 1, 0], [0, 0, 1], [7, 0, 0]]

data = {}
for D in (1, 2, 3, 4):
    model = glc.model(cell, spin=glc.classical_ising())
    for step in directions[:D]:
        model.add_exchange(site, site, step, -1)

    # The order counts two powers of β that belong to the field, so 6 gives β⁴, as in the paper.
    calc = ex.renormalized_high_temperature(model, order=6, arithmetic="rational")
    calc.add_observable("σ", glc.spin("z"))
    chi = calc.run().susceptibility("σ").coefficients
    data[D] = [str(c) for c in chi[1:]]  # χ/β = Σ_x <σ_0 σ_x>

with open("result.json", "w") as f:
    json.dump(data, f)
