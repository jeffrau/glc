"""Compare with Butera and Comi, Phys. Rev. B 52, 6185 (1995), the series printed for N = 3.

The paper gives χ = Σ_x <S_0·S_x> and μ₂ = Σ_x x² <S_0·S_x> in powers of β.
The distance between nearest neighbours is one on both lattices.
"""
import csv
import json
from fractions import Fraction

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

# S_0·S_x has three equal components, so it is three times the correlation of Sˣ.
series = {}
for lattice in ("sc_heis", "bcc_heis"):
    correlations = result[lattice]["correlations"]
    mu2 = [0]*len(correlations[0][1])
    for (a, b, c), correlation in correlations:
        if lattice == "sc_heis":
            r2 = a*a + b*b + c*c
        else:  # Lattice vectors (-1, 1, 1), (1, -1, 1), (1, 1, -1), each of length √3.
            r2 = ((b+c-a)**2 + (a+c-b)**2 + (a+b-c)**2) / 3
        for n, value in enumerate(correlation):
            mu2[n] += 3 * r2 * value
    series[lattice, "chi"] = [3*Fraction(value) for value in result[lattice]["T chi"]]
    series[lattice, "mu2"] = mu2

for row in reference:
    calculated = series[row["model"], row["observable"]][int(row["power"])]
    residual = calculated - Fraction(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= Fraction(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
