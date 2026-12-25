"""Compare with Shevchenko, Kotov and Sushkov, Phys. Rev. B 60, 3305 (1999).

With the strong bond J⊥ = 1, Eq. (8) gives λ = y - w/2 and ν = w. Energy of a triplet, Eq. (17),
    Ω_k = 1 + λ cos 2k + (3/4) λ² - (1/4) λ² cos 4k - (1/2) ν² cos² k.
The rows "one cos n" hold the coefficient of cos 2nk for w and y as in the first column.

Spectral weight at momentum q for λ = 0, to order ν². The first column is q/π.
    S1 = (1/2) sin²(q/2) [1 - (1/2) ν² cos² q]   one triplet, from Eq. (40)
    S2 = (1/4) ν² cos² q sin²(q/2)               bound pair with spin 1, from Eq. (41)
GLC gives the weight per spin in the structure factor of Sᶻ, which has the same normalization.
"""
import csv
import json
from fractions import Fraction

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

series = {}
for run in result["dispersion"]:
    model = f"w{run['w']}y{Fraction(run['y'])}"
    for n, hopping in enumerate(run["hopping"]):
        # Hops by n dimers in both directions give 2 t cos 2nk.
        series[model, f"one cos{n}"] = [(2 if n else 1)*t for t in hopping]
for j, run in enumerate(result["weights"], start=1):
    series[f"{j}/8", "S1"] = run["triplet"]
    series[f"{j}/8", "S2"] = run["bound pair"]

for row in reference:
    calculated = series[row["model"], row["observable"]][int(row["power"])]
    residual = calculated - float(Fraction(row["source"]))
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
