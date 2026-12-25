"""Compare with Tucker, Solid State Communications 25, 367 (1978), p. 369.

"space": Table 3, the coefficients σ(R) of Eq. (1).
"Fourier": Eq. (2), which writes Eq. (1) as a sum of cosines, with X = 1/4 for spin 1/2:
    (1/X) (J/2)⁶ Σ_R σ(R) exp(ik·R) = (J⁶/16) Σ_R σ(R) exp(ik·R).
The coefficient of cos(x kx) cos(y ky) cos(z kz) collects both signs of x, y and z.

Eq. (2) prints 275.5 for (211). Table 3 has σ = 545, which gives 545 × 8/16 = 272.5.
Mason and Tucker, J. Phys. C 13, 837 (1980), p. 838, give the same correction.
"""
import csv
import json

with open("result.json") as f:
    sigma = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

for row in reference:
    R = row["model"]
    calculated = sigma[R]
    if row["observable"] == "Fourier":
        calculated *= 2**sum(x != "0" for x in R)/16

    residual = calculated - float(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
