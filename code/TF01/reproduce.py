"""Marland, J. Phys. A 14, 2047 (1981), Tables 1, 5 and 7.

Ising model in a transverse field λ and a longitudinal field h at zero temperature, with
Pauli matrices σ. On the chain, Eq. (1),
    H = Σ_<ij> (1 - σᶻ_i σᶻ_j) + h Σ_i (1 - σᶻ_i) + λ Σ_i σˣ_i,
and on the square and triangular lattices, Eq. (13),
    H = ¼ Σ_<ij> (1 - σᶻ_i σᶻ_j) + (h/2) Σ_i (1 - σᶻ_i) + λ Σ_i σˣ_i.
Expanded in λ about the state with every σᶻ = 1. The energy and <Sᶻ> are calculated for a set
of small h, and compare.py takes the derivatives at h = 0.
"""
import json
from math import sqrt
import glc

# Lattice vectors, exchange J in -J Sᶻ Sᶻ, field in units of h, highest power of λ and step
# in h. The orders are those of the paper.
lattices = {"chain": ([[1]], 4, 2, 20, 1/512),
            "square": ([[1, 0], [0, 1]], 1, 1, 16, 1/256),
            "triangle": ([[1, 0], [1/2, sqrt(3)/2]], 1, 1, 14, 1/128)}

data = {}
for lattice, (vectors, J, field, order, step) in lattices.items():
    cell = glc.unit_cell(*vectors)
    cell.add_site([0]*len(vectors))
    fields = [i*step for i in range(-6, 7)]
    moments = []
    for h in fields:
        # In terms of S = σ/2. GLC expands in the transverse field, so λ is set to one.
        model = glc.model(cell, spin=0.5, field=[-2, 0, field*h])
        model.add_exchange(glc.neighbours(cell), [[0, 0, 0], [0, 0, 0], [0, 0, -J]])
        # At h < 0 the state with every spin up is no longer the ground state. Its series is
        # the smooth continuation of the one at h > 0, which the derivatives at h = 0 need.
        calc = glc.ising(model, axes=[[0, 0, 1]], order=order, algorithm="sites",
                         symmetry=True, reference_branch="formal" if h < 0 else None)
        calc.add_observable("Sz", glc.spin("z"))
        result = calc.run(threads=8)
        moments.append(result.expectation("Sz").coefficients)
        if h == 0:
            energy = result.energy.coefficients
    data[lattice] = {"h": fields, "Sz": moments, "energy": energy}

with open("result.json", "w") as f:
    json.dump(data, f)
