"""Compare with Dusuel, Kamfor, Orús, Schmidt and Vidal, Phys. Rev. Lett. 106, 107203 (2011),
supplementary Eqs. (1) and (2) at h_x = h_y = 0 and J = 1/2.

The paper prints the ground-state energy per spin e₀ and the gap Δ as exact fractions, in
powers of h_z. GLC gives the energy per vertex of the Ising model. Each vertex comes with one
plaquette, of energy -J = -1/2, and with two links, which carry the spins.
"""
import csv
import json
from fractions import Fraction

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

for row in reference:
    n = int(row["power"])
    if row["observable"] == "energy":
        plaquette = -1/2 if n == 0 else 0
        calculated = (result["energy"][n] + plaquette)/2
    else:
        calculated = result["gap"][n]
    residual = calculated - float(Fraction(row["source"]))
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
