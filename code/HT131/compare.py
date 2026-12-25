"""Compare with Tucker, J. Phys. C 11, 3273 (1978), Eqs. (10)-(13).

The paper gives the second and fourth moments of the diluted chain in closed form. The shortest is
    ω̄²_zz = 4 (J/ħ)² c² X² [G² (1 - cos ka) + L² (1 - cos 2ka)],  X = S(S + 1)/3.
reference.csv has the values of the four formulas for S = 1 and J = ħ = 1. A model is named
"m,G,H,L,F,i", with concentration c = 3/m and ka = iπ/4. Power 2 or 4 is the moment.
"""
import csv
import json

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

for row in reference:
    moments = result[row["model"] + "," + row["observable"]]  # powers 0, 2 and 4
    calculated = moments[int(row["power"])//2]
    residual = calculated - float(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
