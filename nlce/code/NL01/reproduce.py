"""Rigol, Bryant and Singh, Phys. Rev. Lett. 97, 187202 (2006), Figs. 1, 2 and 4.

Spin 1/2 on the kagome lattice, Eq. (3),
    H = Σ_<ij> [Sᶻ_i Sᶻ_j + J⊥ (Sˣ_i Sˣ_j + Sʸ_i Sʸ_j)] + h_x Σ_i Sˣ_i + h_z Σ_i Sᶻ_i.
Entropy and heat capacity per site from the numerical linked cluster expansion in triangles.
Order n has n complete triangles and up to 2n + 1 spins. Order 0 is a single spin.
"""
import csv
import json
import glc

cell = glc.unit_cell([1, 0], [1/2, 0.75**0.5], coordinates="fractional")
for position in ([0, 0], [1/2, 0], [0, 1/2]):
    cell.add_site(position)
bonds = glc.neighbours(cell)
triangles = glc.simplices(3, bonds=bonds)

def exchange(J):
    return [[J, 0, 0], [0, J, 0], [0, 0, 1]]

# With a transverse field alone, turn the spins so that the field is along z and the Ising
# exchange along x. The thermodynamics is the same, and H then conserves the parity of the
# number of up spins, which halves the matrices.
turned = [[1, 0, 0], [0, 0, 0], [0, 0, 0]]

# Exchange, field and largest number of triangles.
runs = {
    "h0": (exchange(0), [0, 0, 0], 6),  # Fig. 1 with the values of h_x
    "h0.01": (turned, [0, 0, 0.01], 6),
    "h0.25": (turned, [0, 0, 0.25], 6),
    "h0.5": (turned, [0, 0, 0.5], 6),
    "h1": (turned, [0, 0, 1], 6),
    "mixed": (exchange(0), [0.5, 0, 0.25], 6),  # Fig. 4, h_x = 0.5 and h_z = 0.25
    "j000_n8": (exchange(0), [0, 0, 0], 8),  # Fig. 2 with the values of J⊥
    "j001_n8": (exchange(0.01), [0, 0, 0], 8),
    "j010_n8": (exchange(0.1), [0, 0, 0], 8),
    "j025_n8": (exchange(0.25), [0, 0, 0], 8),
    "j100_n8": (exchange(1), [0, 0, 0], 8)}

# Evaluate at the temperatures read from the figures.
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))
temperatures = {name: set() for name in runs}
for row in reference:
    if row["temperature"]:
        temperatures[row["model"]].add(float(row["temperature"]))

data = {}
for name, (J, h, order) in runs.items():
    T = sorted(temperatures[name])
    model = glc.model(cell, spin=0.5, field=[-component for component in h])  # GLC has -h·S.
    model.add_exchange(bonds, J)
    # The largest matrices are for 17 spins. Double precision halves their memory, from about
    # 8 GB to 4 GB.
    calc = glc.nlce(model, expansion=triangles, order=order, temperatures=T,
                    arithmetic="double" if order == 8 else None)
    result = calc.run(threads=8)
    # Per site, summed through each order from 0. "graphs" counts the different clusters.
    data[name] = {"T": T, "entropy": result.entropy().values,
                  "heat_capacity": result.heat_capacity().values,
                  "graphs": [n["solves"] for n in result.plan.orders]}

with open("result.json", "w") as f:
    json.dump(data, f)
