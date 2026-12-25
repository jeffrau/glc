"""Compare with Hellmund and Janke, Phys. Rev. B 74, 144201 (2006), Table III.

The table lists a_mn in the averaged susceptibility χ = Σ a_mn qᵐ vⁿ, Eq. (10), with q the fraction of
bonds that are present and v = tanh(βJ0). χ is in units of β, so that a free spin has χ = 1. The
caption gives the terms with m < 4. Here m <= 8 and n <= 9. All a_mn are
integers, and the fit below gives them to within 0.05.
"""
import csv
import json
import numpy as np

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

# The clusters of m bonds give the qᵐ term as a function of v. It is a power series that starts at vᵐ,
# since every bond of a cluster is needed to connect it.
v = np.array(result["v"])

def coefficients(m, number):
    """{n: a_mn} for n <= 9, from a fit of the given number of powers."""
    powers = v[:, None]**np.arange(m, m + number)
    scale = np.linalg.norm(powers, axis=0)  # brings all powers to the same size
    fit = np.linalg.lstsq(powers/scale, result["T chi"][str(m)])[0] / scale
    return dict(enumerate(fit[:10 - m], m))

# Fewer powers cut the series too early, and more amplify rounding. Around 18 the result is stable.
a = {m: coefficients(m, 18) for m in range(9)}
change = max(abs(coefficients(m, number)[n] - a[m][n]) for m in a for n in a[m] for number in (16, 20))
print(f"largest change with 16 or 20 powers: {change:.0e}")

for row in reference:
    calculated = a[int(row["observable"][1:])][int(row["power"])]  # observable is "q" and then m
    residual = calculated - float(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
