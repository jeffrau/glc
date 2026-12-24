"""Sec. IV. Two decoupled dual Ising chains at λ = 0, with Pauli normalization."""
import json
import glc

cell = glc.unit_cell([1])
s, t = cell.add_site([0]), cell.add_site([0])
model = glc.model(cell, spin=0.5, field=[2, 0, 0])
for site in (s, t):
    model.add_exchange(site, site, [1], [[0, 0, 0], [0, 0, 0], [0, 0, -4]])

# The polarization probe couples to the product of spins at the same coordinate.
rung = cell.bond(s, t, [0])
model.add_exchange(rung, 0)
polarization = glc.bond_operator([rung], [[0, 0, 0], [0, 0, 0], [0, 0, 4]])
data = {}
for name, op in [("spin", glc.spin([0, 0, 2], site=s)), ("polarization", polarization)]:
    calc = glc.ising(model, axes=[[0, 0, 1]]*2, order=14, algorithm="sites")
    calc.add_static_response(op)
    response = calc.run().static_response(per="cell")
    data[name] = dict(chi=response.susceptibility.coefficients,
                      moment=response.energy_derivative.coefficients)

with open("result.json", "w") as f:
    json.dump(data, f, indent=2, allow_nan=False)
