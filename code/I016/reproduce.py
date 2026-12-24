"""Competing orders in spin-1 and spin-3/2 XXZ kagome antiferromagnets: A series expansion study"""
import json
from math import sqrt

import glc

data = {}
# Eq. (6) gives 3e₀, the energy per three-spin cell, through order seven.
cell = glc.unit_cell([1, 0, 0], [0.5, sqrt(3)/2, 0], [0, 0, 2],
                     dimension=2, coordinates="fractional")
a, b, c = cell.add_site([0, 0]), cell.add_site([0.5, 0]), cell.add_site([0, 0.5])
model = glc.model(cell, spin=1)
model.add_exchange(glc.neighbours(cell), 1)
# Up triangles form the singlets. Intercell links carry alpha.
calc = glc.local_product(model, order=7, blocks=[[a, b, c]], symmetry=True,
                         limits=dict(worker_batch_size=8))
data["triangles"] = calc.run(threads=2).to_dict()


cell = glc.unit_cell([1,0], [0.5,sqrt(3)/2], coordinates="fractional")
for r in ([0,0], [0.5,0], [0,0.5]):
    cell.add_site(r)

for spin in (1, 1.5):
    for delta in (1, 0.8, 0.6, 0.4, 0.2, 0):
        for phase in ("RT3", "Q0"):
            model = glc.model(cell, spin=spin)
            for bond in glc.neighbours(cell):
                # Eq. (5) is positive along A → B → C → A on up triangles.
                s = sqrt(3)/2 if (bond.b.index-bond.a.index) % 3 == 1 else -sqrt(3)/2
                if phase == "RT3" and any(bond.shift):
                    s = -s  # Reverse the chirality on down triangles only.
                model.add_exchange(bond, [[-0.5,0,-s], [0,delta,0], [s,0,-0.5]])
            for t in (0, 0.5, 1):
                # The longitudinal field t cancels at λ = 1. Both orders agree through λ⁶.
                calc = glc.ising(model, order=9, algorithm="sites", symmetry=True,
                                 axes=[[0,0,1]]*3, auxiliary_field=t)
                r = calc.run(threads=8)  # Share the larger ninth-order site clusters.
                data[f"{spin} {delta} {t} {phase}"] = r.energy.coefficients

with open("result.json", "w") as f:
    json.dump(data, f, indent=2, allow_nan=False)
