"""Compare with Applegate, Oitmaa and Singh, Phys. Rev. B 81, 024505 (2010).

Tables I and II list Padé approximants of the spin-wave velocities vx and vy at λ = 1.
The method is that of Singh and Gelfand, Phys. Rev. B 52, R15695 (1995): near k = 0
    ε(k) = C + D k²,  and v² is the series 2CD at λ = 1.
The spin-1 table prints v/4.

The columns are headed [m/n]. The paper does not say which degree comes first. Here
m is the degree of the denominator, because that reproduces most of the table.
"""
import csv
import json
import glc

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

for row in reference:
    axis, degrees = row["observable"].split("_")  # for example x_43
    denominator, numerator = int(degrees[0]), int(degrees[1])
    branch = result[f"{row['model']} {axis}"]
    v2 = glc.Series(branch["energy"]) * glc.Series(branch["curvature"])  # C and 2D
    calculated = v2.pade(numerator, denominator).evaluate(1)**0.5
    if row["model"].startswith("1_"):
        calculated /= 4
    residual = calculated - float(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
