"""Compare with Butera and Pernici, Phys. Rev. B 83, 054433 (2011), Eqs. (3) and (4).

The coefficient of K² in ln Z per site is
    f_2(h) = 2 M_2² + 32 M_1² M_2  (bcc),   f_2(h) = 3/2 M_2² + 18 M_1² M_2  (sc),
where M_1 and M_2 are the first two derivatives of ln[sinh((2s+1)h/2s) / sinh(h/2s)].
reference.csv holds the coefficients of the powers of h in these formulas. For s = 1/2 they are
powers of t = tanh h, since M_1 = t and M_2 = 1 - t² make f_2 a polynomial of degree 4 in t.
"""
import csv
import json
from fractions import Fraction
from math import factorial

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

# m286m0, m286m1, ... in reference.csv run through s = 1/2 to 3, then sc and bcc, then the even
# powers of h. The power given there is that of K.
f2 = []
for twice_s in range(1, 7):
    s = Fraction(twice_s, 2)
    for lattice in ("sc", "bcc"):
        # The Taylor coefficient of hʲ. The paper divides every spin by s. There are two in
        # each of the two exchange factors and one in each of the j field factors.
        terms = [Fraction(c) / factorial(j) / s**(4+j)
                 for j, c in zip(range(0, 10, 2), result[f"{lattice}_{twice_s}"])]
        if twice_s == 1:  # h = t + t³/3 + ..., so h² = t² + 2t⁴/3 + ...
            terms[2] += Fraction(2, 3) * terms[1]
        f2 += terms

for row in reference:
    calculated = f2[int(row["model"].removeprefix("m286m"))]
    residual = calculated - Fraction(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if residual == 0 else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
