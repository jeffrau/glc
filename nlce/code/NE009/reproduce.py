"""Richter, Heitmann and Steinigeweg, SciPost Phys. 9, 031 (2020), Figs. 2(b), 5 and 9.

Quenches in the transverse-field Ising model, Eq. (1) with J = 1,
    H = -J (Σ_<l,m> σᶻ_l σᶻ_m + g Σ_l σˣ_l),
on the chain, the two-leg ladder and the square lattice. All spins start along z, |↑>, or
along x, |→>. The transverse magnetization per site, <X(t)> = Σ_l <σˣ_l>/L, comes from a
numerical linked cluster expansion in rectangles, Sec. 3.1. Those of a chain are open chains,
and those of a ladder have two legs. The time is in units of 1/J.
"""
import csv
import json
import glc

z, x = [0, 0, 1], [1, 0, 0]

# Lattice, g, direction of the spins at t = 0, and the number of cells in the largest rectangle.
# A cell is one site, or one rung of the ladder.
runs = {
    "F2b": ("chain", 1, z, 18),           # Fig. 2(b)
    "F5a": ("square", 1, x, 10),          # Fig. 5(a)
    "F5b": ("square", 1, z, 10),          # Fig. 5(b)
    "F9a": ("chain", 0.5, x, 15),         # Fig. 9(a)
    "F9b": ("ladder", 0.5, x, 8),         # Fig. 9(b)
    "F9c": ("square", 0.3044, x, 9)}      # Fig. 9(c), a tenth of the critical field 3.044

def ising(lattice, g):
    # With S = σ/2 the coupling is 4J and the field 2gJ.
    coupling = [[0, 0, 0], [0, 0, 0], [0, 0, -4]]
    steps = [[1, 0], [0, 1]] if lattice == "square" else [[1]]
    model = glc.model(glc.unit_cell(*steps), field=[2*g, 0, 0])
    a = model.add_spin(0.5, [0, 0])
    legs = [a, model.add_spin(0.5, [0, 1])] if lattice == "ladder" else [a]
    for leg in legs:
        for step in steps:
            model.add_exchange(leg, leg, step, coupling)
    if lattice == "ladder":
        model.add_exchange(*legs, [0], coupling)
    return model

# Evaluate at the times read from the figures.
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))
times = {name: set() for name in runs}
for row in reference:
    times[row["observable"]].add(float(row["x"]))

data = {}
for name, (lattice, g, direction, order) in runs.items():
    t = sorted(times[name])
    calc = glc.quench_nlce(ising(lattice, g), initial=glc.spin_product(direction), times=t,
                           expansion=glc.rectangles(), order=order, solver="krylov")
    calc.add_expectation("X", glc.spin([2, 0, 0]))
    result = calc.run(threads=8)
    # Per site, summed through rectangles of 1, 2, 3, ... cells.
    data[name] = {"t": t, "X": result.expectation("X").values}

with open("result.json", "w") as f:
    json.dump(data, f)
