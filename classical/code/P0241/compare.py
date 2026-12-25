"""Compare with Saul, Wortis and Stauffer, Phys. Rev. B 9, 4964 (1974), Table I.

With K = βJ, Eqs. (2.4), (2.6) and (2.7) expand
    -βf = -ln(1-τ) + Σ_n p_n Kⁿ                    (log),
    kT χ = Σ_r <S_0 S_r> = τ + Σ_n m_n Kⁿ          (chi),
    Σ_r (r/a)² <S_0 S_r> = Σ_n m'_n Kⁿ             (mu),
with a the distance between nearest neighbours. The table prints the polynomials in τ
    L_n = n! p_n/6,  H_n = n! m_n/12,  S_n = n! m'_n/12.
reference.csv holds their values at τ = 2/3 (zero), 1/2 (half) and 1 (doublet), and τ itself
as the constant term of chi. Integer coefficients are exact. The others allow half a unit in
the last printed digit of each, and their sums are rounded to integers.

L_13, H_11 and H_12 disagree at τ = 1. The paper warns that the computer output behind the
decimals had only 12 to 13 significant figures, and that L_13 and H_12 are approximate at best.
Within its rounding, H_12 gives the coefficient 1634741163188 of v¹², v = tanh K, that Moore,
Jasnow and Wortis, Phys. Rev. Lett. 22, 940 (1969), print and mark as doubtful. Sykes et al.,
J. Phys. A 5, 640 (1972), have 1634743178420, like GLC.
"""
import csv
import json
from fractions import Fraction
from math import factorial

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

for row in reference:
    n = int(row["power"])
    calculated = Fraction(result[row["model"]][row["observable"]][n])
    if n > 0:
        calculated *= Fraction(factorial(n), 6 if row["observable"] == "log" else 12)
    residual = calculated - Fraction(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= Fraction(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
