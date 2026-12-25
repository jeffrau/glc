"""Compare with Burkard, Schneider and Sbierski, Phys. Rev. B 113, 075102 (2026), Eq. (7).

With x = J/T the paper writes the correlator as
    T G_d(iν) = p⁽⁰⁾(x)                              for m = 0,
              = Σ_{r≥1} p⁽²ʳ⁾(x) (x/2πm)²ʳ            for ν = 2πmT and m ≠ 0.
GLC gives p⁽⁰⁾ = T χ_d. The expansion of G in 1/ν has the coefficients (-1)ʳ⁺¹ 2 M_{2r-1}, so
with J = 1, p⁽²ʳ⁾ = (-1)ʳ⁺¹ 2T M_{2r-1}. The factor T lowers the power of β by one.
The published values were calculated with the authors' graph data.
"""
import csv
import json
from fractions import Fraction

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

for row in reference:
    d = int(row["model"].removeprefix("chain d="))
    power = int(row["power"])
    r = int(row["observable"].removeprefix("p")) // 2  # p0, p2, p4, ... are p⁽²ʳ⁾
    if r == 0:
        calculated = result["chi"][d][power+1]
    else:
        calculated = (-1)**(r+1) * 2*result["M"][str(2*r-1)][d][power+1]

    residual = calculated - float(Fraction(row["source"]))
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
