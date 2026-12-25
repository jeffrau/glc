"""Compare with Zheng et al., Phys. Rev. B 63, 144410 (2001), Table I.

The table lists every nonzero coefficient of Δ₂(r, δ₁, δ₂)/4 through λ⁶. A pair of particles at
i, j goes to k, l, with r = (i + j - k - l)/2, δ₁ = i - j and δ₂ = k - l, Eqs. (39)-(41).
The observable "Delta2/4 (a,b,c)" has 2r = a, δ₁ = b and δ₂ = c.

Only positive δ₁ and δ₂ appear. Each of the two pairs can be written in either order, so one entry
stands for four terms of the sum in Eq. (55). Then Δ₂/4 is the matrix element between unordered
pairs, which is what GLC gives. The paper does not explain the 4, but the free-fermion solution
confirms this reading: each entry is minus the coefficient of cos[(δ₁ + δ₂)q] in Eq. (58).
"""
import csv
import json

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

series = {}
for element in result:
    d1, d2 = element["from"], element["to"]
    two_r = 2*element["shift"] + d1 - d2
    series[f"Delta2/4 ({two_r},{d1},{d2})"] = element["series"]

for row in reference:
    calculated = series[row["observable"]][int(row["power"])]
    residual = calculated - float(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

# The table should be complete.
printed = {(row["observable"], int(row["power"])) for row in reference}
others = [abs(c) for name, terms in series.items() for n, c in enumerate(terms) if (name, n) not in printed]
print("largest coefficient missing from the table:", max(others))

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
