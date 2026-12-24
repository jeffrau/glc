"""Half-filled hypercubic antiferromagnet. Jz = 1, V = 0."""
import json
from fractions import Fraction
import glc

data = {}
for d, cell in [(2, glc.unit_cell([1, 1], [1, -1])),
                (3, glc.unit_cell([0, 1, 1], [1, 0, 1], [1, 1, 0]))]:
    model = glc.model(cell)
    a = model.add_spin(0.5, [0]*d)
    b = model.add_spin(0.5, [1] + [0]*(d-1))
    model.add_exchange(glc.neighbours(cell), Fraction(1, d))
    axes = [[0, 0, 1], [0, 0, -1]]
    calc = glc.ising(model, axes=axes, order=4, algorithm="sites", arithmetic="rational")
    calc.add_observable("m", glc.spin("z", weights=[1, -1]))
    r = calc.run(threads=1)
    model = glc.model(cell, spin=0.5)
    model.add_exchange(glc.neighbours(cell), 1/d)
    # Approach zero from the side selecting the same Néel state.
    energies = []
    for step in (10000, 20000):
        for i in range(1, 5):
            h = i / step
            model.set_field(a, [0, 0, h])
            model.set_field(b, [0, 0, -h])
            e = glc.ising(model, axes=axes, order=4, algorithm="sites")
            energies.append(e.run(threads=1).energy.coefficients)
    data[f"{d}D"] = {"E": r.energy.coefficients_text,
                     "m": r.expectation("m").coefficients_text,
                     "fields": energies}

from itertools import product
# Generalized ladders are infinite only in the first direction.
for d in [2, 3]:
    cell = glc.unit_cell([2])
    coordinates = list(product(range(2), repeat=d))
    spins = {v: cell.add_site([i/len(coordinates)]) for i,v in enumerate(coordinates)}
    model = glc.model(cell, spin=.5)
    for v,a in spins.items():
        for k in range(d):
            if k and v[k]:
                continue
            w = list(v)
            w[k] = 1-w[k]
            model.add_exchange(a, spins[tuple(w)], [v[k]], Fraction(1,d))
    axes = [[0,0,(-1)**sum(v)] for v in spins]
    c = glc.ising(model, axes=axes, order=4, algorithm="sites", arithmetic="rational")
    data[f"ladder{d}"] = {"E": c.run(threads=1).energy.coefficients_text}

# Pinned holes at t = 0. Compare two spacings for each arrangement.
for L in (6,8):
    square = list(product(range(L), repeat=2))
    vacancies = {"bulk": [], "single": [(0,0)], "near": [(0,0),(1,0)],
                 "axial": [(0,0),(2,0)], "diagonal": [(0,0),(1,1)],
                 "wall": [(0,y) for y in range(L)],
                 "zigzag": [(x,y) for x,y in square if (x+y)%L in (0,1)]}
    for name, holes in vacancies.items():
        cell = glc.unit_cell([L,0],[0,L],coordinates="cartesian")
        axes = []
        for x,y in square:
            if (x,y) not in holes:
                cell.add_site([x,y])
                axes.append([0,0,(-1)**(x+y)])
        m = glc.model(cell, spin=.5)
        m.add_exchange(glc.neighbours(cell), Fraction(1,2))
        c = glc.ising(m, axes=axes, order=2, algorithm="sites", arithmetic="rational")
        data[f"{name}{L}"] = c.run(threads=1).energy.coefficients_text
with open("result.json", "w") as f:
    json.dump(data,f,indent=2,allow_nan=False)
