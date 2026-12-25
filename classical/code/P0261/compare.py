"""Compare with Oitmaa and Enting, J. Phys.: Condens. Matter 18, 10931 (2006), Appendix A.

Names in reference.csv:
    full, half    p = 1 and p = 1/2, where p = <S²> of a free B site, Eq. (4). The coefficients of Kⁿ
                  are the polynomials of Appendix A summed at this p,
        log       A_n of -βf per site, Eq. (2),
        chi       G_n of kTχ per site, Eq. (3), for the moment σ/2 on A and S on B.
"""
import csv
import json
from fractions import Fraction

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))
values = {}

# At p = 1 all sites were equal, with moment ±1. Even powers of K join sites of the
# same sublattice, with moments (1/2)² and 1², on average 5/8. Odd powers join A to B, giving 1/2.
for n, c in enumerate(result["p=1"]["log Z"]):
    values["full", "log", n] = Fraction(c)
for n, c in enumerate(result["p=1"]["chi"]):
    values["full", "chi", n] = Fraction(c) * (Fraction(1, 2) if n % 2 else Fraction(5, 8))
# At p = 1/2 the results are per cell of one A and one B site.
for n, c in enumerate(result["p=1/2"]["log Z"]):
    values["half", "log", n] = Fraction(c)/2
for n, c in enumerate(result["p=1/2"]["chi"]):
    values["half", "chi", n] = Fraction(c)/2

for row in reference:
    calculated = values[row["model"], row["observable"], int(row["power"])]
    residual = calculated - Fraction(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= Fraction(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
