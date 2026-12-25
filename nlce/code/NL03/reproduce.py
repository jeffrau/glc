"""Rigol and Singh, Phys. Rev. B 76, 184403 (2007). Kagome antiferromagnet, S = 1/2.

Exchange anisotropy, Eqs. (1) and (4), with J = 1 and g μ_B = 1,
    H = Σ_<ij> [S_i·S_j + Δ (Sˣ_i Sˣ_j + Sʸ_i Sʸ_j)] - h Σ_i S^α_i,
and quenched dilution of the Heisenberg model, Eqs. (7) and (8). Entropy, heat capacity and
susceptibility at h = 0, from numerical linked cluster expansions in triangles. Order n has
n triangles and up to 2n + 1 spins. Order 0 is a single spin.
"""
import csv
import json
import glc

cell = glc.unit_cell([1, 0], [1/2, 0.75**0.5], coordinates="fractional")
for position in ([0, 0], [1/2, 0], [0, 1/2]):
    cell.add_site(position)
bonds = glc.neighbours(cell)
triangles = glc.simplices(3, bonds=bonds)

# Δ, field direction and order. For a field in the plane the paper stops at six triangles.
runs = {
    "ep1z8": (0.1, "z", 8), "ep2z8": (0.2, "z", 8), "ep3z8": (0.3, "z", 8),
    "ea1z8": (-0.1, "z", 8), "ea2z8": (-0.2, "z", 8), "ea3z8": (-0.3, "z", 8),
    "ea1x6": (-0.1, "x", 6), "ea2x6": (-0.2, "x", 6), "ea3x6": (-0.3, "x", 6),
    "iso8": (0, "z", 8)}

# Evaluate at the temperatures read from the figures.
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))
temperatures = {name: set() for name in runs}
for row in reference:
    temperatures[row["model"]].add(float(row["temperature"]))
    if row["channel"] == "powder":  # This average also needs the field along z.
        temperatures[row["model"].replace("x6", "z8")].add(float(row["temperature"]))

data = {}
for name, (Delta, axis, order) in runs.items():
    T = sorted(temperatures[name])
    model = glc.model(cell, spin=0.5)
    model.add_exchange(bonds, [[1 + Delta, 0, 0], [0, 1 + Delta, 0], [0, 0, 1]])
    # A field along x mixes all 8192 states of 13 spins. That takes 13 GB, above the default limit.
    calc = glc.nlce(model, expansion=triangles, order=order, temperatures=T,
                    limits={"max_local_workspace_bytes": 24*1024**3})
    calc.add_observable(axis, glc.spin(axis))
    result = calc.run(threads=8)
    # Values per spin, summed through each order.
    data[name] = {"T": T, "S": result.entropy().values, "C": result.heat_capacity().values,
                  "X": result.susceptibility(axis).values}

# With vacancies a cluster falls into connected pieces. The file lists every piece of up to
# 16 spins. Each is solved here as one isolated cell, and compare.py averages over vacancies.
with open("vacancies.json") as f:
    pieces = json.load(f)
data["pieces"] = {}
for name, piece in pieces.items():
    n = piece["sites"]
    isolated = glc.unit_cell([1])
    sites = [isolated.add_site([i/n]) for i in range(n)]
    model = glc.model(isolated, spin=0.5)
    for i, j in piece["bonds"]:
        model.add_exchange(sites[i], sites[j], [0], 1)
    calc = glc.nlce(model, expansion=glc.cells(), order=1, temperatures=data["iso8"]["T"])
    calc.add_observable("z", glc.spin("z"))
    result = calc.run()
    data["pieces"][name] = {"S": result.entropy(per="cell").at_order(1),
                            "C": result.heat_capacity(per="cell").at_order(1),
                            "X": result.susceptibility("z", per="cell").at_order(1)}

with open("result.json", "w") as f:
    json.dump(data, f)
