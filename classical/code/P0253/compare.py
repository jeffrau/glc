"""Compare with Singh and Chakravarty, Phys. Rev. B 36, 546 (1987), Eq. (C11).

    χ_EA = 1 + 6w + 30w² + 150w³ + 582w⁴ + ...,  w = tanh²(J/kT),
on the simple cubic lattice. The mean over the sixteen patterns of signs is χ_EA in powers of J/kT.
"""
import csv
import json
import numpy as np

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

# With K = J/kT only even powers of K remain.
chi = np.mean(result, axis=0)
# K = artanh(√w) gives K² = w + 2w²/3 + 23w³/45, K⁴ = w² + 4w³/3 and K⁶ = w³.
in_w = [chi[0], chi[2], chi[4] + 2*chi[2]/3, chi[6] + 4*chi[4]/3 + 23*chi[2]/45]

for row in reference:
    calculated = in_w[int(row["power"])]
    residual = calculated - float(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
