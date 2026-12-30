"""Use the inferred fermion operator for the initial circles in Fig. 2.
The boson column is a diagnostic. Fig. 5(a) uses the energy change in Eq. (5).
"""
import csv
import json
from math import cos, pi, fsum

with open("reference.csv") as f:
    rows = list(csv.DictReader(f))
with open("result.json") as f:
    data = json.load(f)

# For each distance the difference of the two open sums is the NLCE through 14.
# Positive and negative separations contribute equally. The horizontal axis is k/π.
def occupation(kind, x):
    chain = data["intervals"]
    corr = [a-b for a, b in zip(chain["14"][kind], chain["13"][kind], strict=True)]
    return corr[0] + 2*fsum(c*cos(pi*x*r) for r, c in enumerate(corr[1:], 1))

for row in rows:
    x = float(row["x"])
    source = float(row["source"])
    if row["observable"] == "profile":
        actual = occupation("fermion", x)
        boson = occupation("boson", x)
        row.update(boson=boson, boson_residual=boson-source)
    elif row["observable"] == "energy":
        i = data["temperatures"].index(x)
        e13, e14 = (data["energy"][order][i] for order in ("13", "14"))
        actual = abs(e13-e14)/abs(e14)
    else:
        raise ValueError(row["observable"])
    residual = actual-source
    row.update(actual=actual, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, rows[0])
    writer.writeheader()
    writer.writerows(rows)
print(sum(r["status"] == "match" for r in rows), "of", len(rows), "agree")
