"""Compare with Minakawa, Nasu and Koga, Phys. Rev. B 99, 104408 (2019), Eqs. (12), (15), (16).

J_eff is the field on the pseudospins in H_eff = -J_eff Σ_r σˣ_r, for Jy = 0 and Jz = 1. There
it is one power of Jx, of order 4S. A uniform σˣ = ±1 has the energy ∓J_eff per z bond, so
    J_eff = (E_odd - E_even)/2.
"""
import csv
import json
from fractions import Fraction

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

J_eff = {}
for S, energy in result.items():
    J_eff[f"spin{S}"] = [(odd - even)/2 for even, odd in zip(energy["even"], energy["odd"])]
    print(f"S = {S}: largest coefficient below order 4S:", max(map(abs, J_eff[f"spin{S}"][:-1])))

for row in reference:
    calculated = J_eff[row["model"]][int(row["power"])]
    residual = calculated - Fraction(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
