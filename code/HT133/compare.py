"""Compare with McFadden and Tahir-Kheli, Phys. Rev. B 1, 3649 (1970), Eqs. (2.13)-(2.14).

The paper gives the second and fourth moments as sums over neighbours R. The shortest is
    <ω²>_zz = 16 X² Σ_R (1 - e^{iK·R}) I₊(R)²,  X = S(S + 1)/3.
reference.csv has the values of the four formulas on the chain with I0(1) = 1. A model is named
"S,I₊(1),I0(2),I₊(2),i" with K = iπ/4. Power 2 or 4 is the moment.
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
