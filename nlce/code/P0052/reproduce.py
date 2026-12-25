"""Mulanix, Almada and Khatami, Phys. Rev. B 99, 205113 (2019), Fig. 2(a), clean system.

Ising antiferromagnet on the square lattice, Eq. (1) without disorder,
    H = J Σ_<ij> Sᶻ_i Sᶻ_j,  Sᶻ = ±1/2 and J = 1.
Numerical linked cluster expansion in sites. Order n sums the weights of all connected
clusters of up to n sites. The figure shows the energy per spin at orders 16 and 17.
"""
import csv
import json
from math import fsum
import glc

ising = [[0, 0, 0], [0, 0, 0], [0, 0, 1]]

# Evaluate at the temperatures read from the figure.
with open("reference.csv") as f:
    T = sorted({float(row["x"]) for row in csv.DictReader(f)})

# In zero field, log Z of a cluster that falls apart when one site is removed is the sum for
# its parts minus log 2. Its energy is the sum of theirs and its weight is zero. The file
# lists the other clusters through 17 sites, once for all shapes with the same energy. Its
# entries "16" and "17" say how often that energy enters the sum per site at each order,
# after subtraction of the smaller clusters inside the larger ones.
with open("graphs.json") as f:
    graphs = json.load(f)

energy = {}
for name, graph in graphs.items():
    # Order one in cells is this open cluster by itself. Double precision is enough here.
    n = graph["sites"]
    cell = glc.unit_cell([1])
    spins = [cell.add_site([i/n]) for i in range(n)]
    model = glc.model(cell, spin=0.5)
    for i, j in graph["bonds"]:
        model.add_exchange(spins[i], spins[j], [0], ising)
    calc = glc.nlce(model, expansion=glc.cells(), order=1, temperatures=T, arithmetic="double")
    energy[name] = calc.run().energy_per_cell.at_order(1)

data = {"T": T}
for order in ("16", "17"):
    data[order] = [fsum(graph[order]*energy[name][k] for name, graph in graphs.items())
                   for k in range(len(T))]

with open("result.json", "w") as f:
    json.dump(data, f)
