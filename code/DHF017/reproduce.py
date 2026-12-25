"""Zheng, Hamer and Singh, Phys. Rev. Lett. 91, 037206 (2003), Fig. 1.

Alternating spin-1/2 chain, Eq. (11),
    H = Σ_i [S_{2i}·S_{2i+1} + λ S_{2i-1}·S_{2i}],
expanded in λ about isolated dimers through order 11. Integrated structure factor S(k)
and the part S_1p(k) from states with one triplet. d is the distance between dimers and
the two spins of a dimer are d/2 apart.
"""
import csv
import json
import glc

cell = glc.unit_cell([1])
a, b = cell.add_site([0]), cell.add_site([0.5])
model = glc.model(cell, spin=0.5)
model.add_exchange(a, b, [0], 1)
model.add_exchange(b, a, [1], 1)

# Evaluate at the points x = kd/π read from the figure. GLC counts momenta in units of 2π/d.
with open("reference.csv") as f:
    points = sorted({float(row["x"]) for row in csv.DictReader(f)})
momenta = [[x/2] for x in points]

calc = glc.local_product(model, blocks=[[a, b]], order=11)
calc.add_excitations(momenta=momenta)
calc.add_dynamical_structure_factor({"Sz": glc.spin("z")})
calc.add_static_structure_factor({"Sz": glc.spin("z")}, momenta=momenta)
result = calc.run()

data = {"x": points,
        "S": [result.variance("Sz", momentum=q).coefficients for q in momenta],
        "S1": [result.one_particle_weight("Sz", momentum=q).coefficients for q in momenta]}
with open("result.json", "w") as f:
    json.dump(data, f)
