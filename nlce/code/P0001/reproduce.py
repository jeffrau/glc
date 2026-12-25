"""Rigol and Singh, Phys. Rev. Lett. 98, 207204 (2007), Figs. 3 and 5.

Kagome antiferromagnet, S = 1/2, Eq. (1) with J = 1 and g μ_B = 1,
    H = J Σ_<ij> S_i·S_j - g μ_B h Σ_i Sᶻ_i.
Uniform susceptibility per site at h = 0, Eq. (2), from the numerical linked cluster expansion
in triangles, for the pure lattice and with quenched vacancies, Eq. (4). Order n has n complete
triangles and up to 2n + 1 spins. Order 0 is a single spin.
"""
import csv
import json
import glc

# Evaluate at the temperatures read from the figures. The curve with vacancies needs both
# calculations below.
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))
all_T = sorted({float(row["temperature"]) for row in reference})
diluted_T = sorted({float(row["temperature"]) for row in reference if row["parameter"]})

cell = glc.unit_cell([1, 0], [1/2, 0.75**0.5], coordinates="fractional")
for position in ([0, 0], [1/2, 0], [0, 1/2]):
    cell.add_site(position)
bonds = glc.neighbours(cell)
model = glc.model(cell, spin=0.5)
model.add_exchange(bonds, 1)
# The matrices for the 17 spins of eight triangles take 8.6 GB, just above the default limit
# of 8 GiB. The limit is for all threads together.
calc = glc.nlce(model, expansion=glc.simplices(3, bonds=bonds), order=8, temperatures=all_T,
                limits={"max_local_workspace_bytes": 24*1024**3})
calc.add_observable("z", glc.spin("z"))
result = calc.run(threads=8)
# Values per site, summed through each order.
data = {"pure": {"T": all_T, "X": result.susceptibility("z").values}}

# With vacancies a cluster falls into connected pieces. The file lists every piece of up to
# 16 spins. Each is solved here as one isolated cell, and compare.py averages over vacancies.
with open("vacancies.json") as f:
    pieces = json.load(f)
data["pieces"] = {"T": diluted_T, "X": {}}
for name, piece in pieces.items():
    n = piece["sites"]
    isolated = glc.unit_cell([1])
    sites = [isolated.add_site([i/n]) for i in range(n)]
    model = glc.model(isolated, spin=0.5)
    for i, j in piece["bonds"]:
        model.add_exchange(sites[i], sites[j], [0], 1)
    calc = glc.nlce(model, expansion=glc.cells(), order=1, temperatures=diluted_T)
    calc.add_observable("z", glc.spin("z"))
    result = calc.run()
    data["pieces"]["X"][name] = result.susceptibility("z", per="cell").at_order(1)

with open("result.json", "w") as f:
    json.dump(data, f)
