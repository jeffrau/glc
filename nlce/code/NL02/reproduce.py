"""Rigol, Bryant and Singh, Phys. Rev. E 75, 061118 (2007). Square and triangular lattices.

Numerical linked cluster expansions with S = 1/2 and nearest-neighbour bonds,
    Heisenberg  H = Σ_<ij> S_i·S_j,    Eq. (12), Fig. 4 and Table III,
    Ising       H = Σ_<ij> Sˣ_i Sˣ_j,  Eq. (14), Figs. 9, 13 and 14, Table VI.
Every tensor below has the Ising axis along z. The thermodynamics is the same.
"""
import csv
import json
import glc

ising = [[0, 0, 0], [0, 0, 0], [0, 0, 1]]

# Evaluate at the temperatures read from the figures.
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))
T = {}
for row in reference:
    if row["temperature"]:
        T.setdefault(row["model"], set()).add(float(row["temperature"]))
T = {model: sorted(values) for model, values in T.items()}

def counts(result):
    """Graphs and embeddings per site at each order, as in Tables III and VI."""
    sites = len(result.plan.unit_incidence)  # in a unit cell
    return {"graphs": [n["solves"] for n in result.plan.orders],
            "embeddings": [n["translated"]/sites for n in result.plan.orders]}

# Square lattice, Heisenberg. Every second square of the lattice is a unit, so that each
# bond belongs to one unit. Order n has n squares and order 0 is a single spin.
cell = glc.unit_cell([1, 1], [-1, 1])
a, b = cell.add_site([0, 0]), cell.add_site([1, 0])
model = glc.model(cell, spin=0.5)
model.add_exchange(glc.neighbours(cell), 1)
squares = glc.units([[a, b, a.at([1, 0]), b.at([0, 1])]])
result = glc.nlce(model, expansion=squares, order=4, temperatures=T["squares"]).run(threads=8)
data = {"squares": {"T": T["squares"], "energy": result.energy.values, **counts(result)}}

# Triangular lattice, Ising. The units are the triangles that point up.
cell = glc.unit_cell([1, 0], [1/2, 0.75**0.5])
a = cell.add_site([0, 0])
model = glc.model(cell, spin=0.5)
model.add_exchange(glc.neighbours(cell), ising)
triangles = glc.units([[a, a.at([1, 0]), a.at([0, 1])]])
result = glc.nlce(model, expansion=triangles, order=8, temperatures=T["triangles"]).run(threads=8)
data["triangles"] = {"T": T["triangles"], "entropy": result.entropy().values,
                     "heat_capacity": result.heat_capacity().values, **counts(result)}

# Square lattice, Ising, in connected clusters of up to 15 sites. In zero field, log Z of a
# graph that falls apart when one site is removed is the sum for its parts minus log 2, so
# it adds nothing to the heat capacity. The file lists the 84 graphs that do contribute.
# Each is solved here as one isolated cell, and compare.py adds them up.
with open("graphs.json") as f:
    graphs = json.load(f)
data["graphs"] = {"T": T["squareIsing"]}
for name, graph in graphs.items():
    n = graph["sites"]
    cell = glc.unit_cell([1])
    sites = [cell.add_site([i/n]) for i in range(n)]
    model = glc.model(cell, spin=0.5)
    for i, j in graph["bonds"]:
        model.add_exchange(sites[i], sites[j], [0], ising)
    result = glc.nlce(model, expansion=glc.cells(), order=1, temperatures=T["squareIsing"]).run()
    data["graphs"][name] = result.heat_capacity(per="cell").at_order(1)

with open("result.json", "w") as f:
    json.dump(data, f)
