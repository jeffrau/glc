"""Compare with Fig. 2 of Wiedmann et al., Phys. Rev. Research 6, 013191 (2024).

The right inset shows the kink of the ground-state energy at the self-dual point J/Γ = 1, as
the angle of Eq. (3) in degrees,
    β = |arctan(slope just above 1)| - |arctan(slope just below 1)|,
against 1/order for the numerical linked cluster expansion (filled circles). With x = J/Γ, the
energy per site in units of Γ is e(x) below 1. Self-duality gives x e(1/x) above 1. The slopes
at x = 1 are e'(1) and e(1) - e'(1). Order 2n contains clusters of up to n triangles.
"""
import csv
import json
from math import atan, degrees

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

for row in reference:
    n = int(row["power"])//2
    energy, slope = result["energy"][n - 1], result["slope"][n - 1]
    beta = degrees(abs(atan(energy - slope)) - abs(atan(slope)))
    residual = beta - float(row["source"])
    row.update(actual=beta, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
