"""Tang, Khatami and Rigol, Comput. Phys. Commun. 184, 557 (2013), Figs. 4 and 5, Tables 1 and 2.

Spin-1/2 Heisenberg antiferromagnet, H = J Σ_<ij> S_i·S_j with J = 1, Eq. (15), on
    open  the 4 × 4 square lattice with open edges, Fig. 1,
    bulk  the infinite square lattice.
Numerical linked cluster expansion in connected clusters of up to 11 sites, Eqs. (5) and (6).
The paper goes to 16 sites (open) and 15 (bulk). Energy, entropy and heat capacity per site.
"""
import csv
import json
import glc

# One cell of 6 × 6 lattice spacings holds the 4 × 4 lattice, so neighbouring copies do not touch.
patch = glc.unit_cell([6, 0], [0, 6])
for x in range(4):
    for y in range(4):
        patch.add_site([x, y])
square = glc.unit_cell([1, 0], [0, 1])
square.add_site([0, 0])

# Evaluate at the temperatures read from the figures.
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

data = {}
for name, cell in [("open", patch), ("bulk", square)]:
    T = sorted({float(row["temperature"]) for row in reference
                if row["model"] == name and row["temperature"]})
    model = glc.model(cell, spin=0.5)
    model.add_exchange(glc.neighbours(cell), 1)
    calc = glc.nlce(model, expansion=glc.sites(), symmetry=True, order=11, temperatures=T)
    result = calc.run(threads=8)
    data[name] = {"T": T}
    # Figs. 4 and 5 show these orders and higher ones.
    for quantity, series in [("energy", result.energy), ("entropy", result.entropy()),
                             ("heat_capacity", result.heat_capacity())]:
        data[name][quantity] = {n: series.at_order(n) for n in (6, 7, 10, 11)}
    # Numbers of clusters with n sites, per unit cell: all of them ("translated"), those not
    # related by a symmetry of the lattice, and those with different graphs ("solves").
    for count in ("translated", "representatives", "solves"):
        data[name][count] = {n["order"]: n[count] for n in result.plan.orders}

with open("result.json", "w") as f:
    json.dump(data, f)
