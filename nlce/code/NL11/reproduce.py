"""Smith et al., Phys. Rev. X 12, 021015 (2022). Ce2Zr2O7 with vacancies.

Pseudospin 1/2 on the pyrochlore lattice, Eq. (2),
    H = Σ_<ij> [Ja Sᵃ_i Sᵃ_j + Jb Sᵇ_i Sᵇ_j + Jc Sᶜ_i Sᶜ_j].
Numerical linked cluster expansion in tetrahedra: the heat capacity to fourth order without
vacancies (Fig. 6) and with 5% (Fig. 13), and the susceptibility to second order with 14%
(Fig. 7).
"""
import csv
import json
import glc

k_B = 0.08617333262145  # meV/K

# Ja, Jb and Jc in meV.
exchange = {"A": (0.064, 0.063, 0.011), "B": (0.089, -0.007, -0.027),
            "Ap": (0.067, 0.067, 0.012), "Bp": (0.089, 0.006, -0.037)}

def coupling(Ja, Jb, Jc):
    return [[Ja, 0, 0], [0, Jb, 0], [0, 0, Jc]]

# Evaluate at the temperatures (K) read from the figures. compare.py subtracts from each curve
# of Fig. 7 its value at the last temperature where it is visible, listed here by π/θ.
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))
highest = {"0": 2.991190714763, "8": 2.994697728791, "4": 2.982423179693}
temperatures = {"chi": set(highest.values())}
for row in reference:
    name = "chi" if row["observable"] == "chi" else row["model"]
    temperatures.setdefault(name, set()).add(float(row["x"]))
T = {name: sorted(values) for name, values in temperatures.items()}
data = {"T": T, "highest": highest}

# Without vacancies the sums come from the lattice expansion.
cell = glc.unit_cell([0, 1, 1], [1, 0, 1], [1, 1, 0], coordinates="fractional")
for position in ([0, 0, 0], [1/2, 0, 0], [0, 1/2, 0], [0, 0, 1/2]):
    cell.add_site(position)
bonds = glc.neighbours(cell)
for name in ("A", "B"):
    model = glc.model(cell, spin=0.5)
    model.add_exchange(bonds, coupling(*exchange[name]))
    # Double precision is enough here, and faster for the 8192 states of 13 spins.
    calc = glc.nlce(model, expansion=glc.simplices(4, bonds=bonds), order=4,
                    temperatures=[k_B*t for t in T[name]], arithmetic="double")
    heat = calc.run(threads=8).heat_capacity()
    data[name] = {n: heat.at_order(n) for n in (2, 3, 4)}

# With vacancies a cluster of tetrahedra falls into connected pieces. The file lists every
# different piece. Each is solved here as one isolated cell, and compare.py averages.
with open("pieces.json") as f:
    pieces = json.load(f)

def isolated(piece, J, T):
    n = piece["sites"]
    cell = glc.unit_cell([1])
    spins = [cell.add_site([i/n]) for i in range(n)]
    model = glc.model(cell, spin=0.5)
    for i, j in piece["bonds"]:
        model.add_exchange(spins[i], spins[j], [0], coupling(*J))
    return glc.nlce(model, expansion=glc.cells(), order=1, temperatures=[k_B*t for t in T],
                    arithmetic="double")

for name in ("Ap", "Bp"):
    data[name] = {}
    for key, piece in pieces["heat"].items():
        result = isolated(piece, exchange[name], T[name]).run()
        data[name][key] = result.heat_capacity(per="cell").at_order(1)

# Response along a cubic axis, for pseudospins along each of a, b and c. The local z axes of
# the four sublattices have projections ±1/√3 on the cubic axis. "signs" lists these signs.
data["chi"] = {}
for key, piece in pieces["chi"].items():
    calc = isolated(piece, exchange["A"], T["chi"])
    for axis in "xyz":
        calc.add_expectation(axis, glc.spin(axis, weights=piece["signs"]))
        calc.add_susceptibility(axis)
    result = calc.run()
    data["chi"][key] = [result.susceptibility(axis, per="cell").at_order(1) for axis in "xyz"]

with open("result.json", "w") as f:
    json.dump(data, f)
