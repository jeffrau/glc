"""Hamer and Irving, Table 1. Zero-temperature expansion in exchange / transverse field."""
from math import sqrt
import json
import glc

data = {}
for lattice, vector, order in [("square", [0,1,0], 7), ("triangular", [0.5,sqrt(3)/2,0], 6)]:
    cell = glc.unit_cell([1,0,0], vector, [0,0,2], dimension=2)
    cell.add_site([0,0])
    # Pauli matrices are 2S. The reference field is -2 Sz and exchange is -4 x Sx Sx.
    model = glc.model(cell, spin=0.5, field=[0,0,2])
    model.add_exchange(glc.neighbours(cell), [[-4,0,0], [0,0,0], [0,0,0]])
    calc = glc.ising(model, axes=[[0,0,1]], order=order, algorithm="sites",
                     arithmetic="rational", symmetry=True)
    calc.add_excitations(momenta=[[0,0]])
    result = calc.run(threads=4)
    # The longitudinal probe is along the ordering axis x and needs floating arithmetic.
    response = glc.ising(model, axes=[[0,0,1]], order=order, algorithm="sites", symmetry=True)
    response.add_static_response(glc.spin([2,0,0]))
    data[lattice] = dict(energy=result.energy.coefficients,
                         gap=result.band_series([0,0]).coefficients,
                         chi=response.run(threads=4).static_response().susceptibility.coefficients)

with open("result.json", "w") as f:
    json.dump(data, f, default=str, allow_nan=False)
