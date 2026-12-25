"""Compare with Reeve and Betts, J. Phys. C 8, 2642 (1975), Tables A1-A3 and Eqs. (A2.1)-(A2.3).

Tables A1-A3 list c̄_n in Y = p + Σ c̄_n(K) pⁿ, Eq. (A1.1), at K = Kc(1)/t. Y is the variance
of Σ 2Sˣ per site of the lattice.
Eqs. (A2.1)-(A2.3) give the coefficient of Kⁿ in f as a polynomial in p. The published values
here are the sums of these polynomials at p = 1.

The tables were not calculated at exactly the printed Kc(1)/t. A pair of sites gives
c̄_2 = z tanh(K/2) for z neighbours, so the printed c̄_2 shows the K that was used:
    fcc  Kc(1)/t rounded to three decimals.
    bcc  1/(2.902 t) rounded to four decimals.
    sc   1/(2.02 t) rounded to four decimals, except 2.4750 in place of 2.4752 at t = 0.2.
Here 2.902 and 2.02 are the kTc/J of Can. J. Phys. 48, 1566 (1970). The printed Kc(1) = 0.344 and
0.495 are their inverses cut to three decimals.
At these K all but one of the 110 entries agree, the exception being -1029.74 (sc, t = 0.2), which
is cut off and not rounded. This is inferred from the numbers. The comparison keeps the
printed Kc(1), and most entries disagree.

The K⁶ term of f on bcc also disagrees. Its p⁵ coefficient is printed as -3 11/2250. With -3 the
sum would be 541/360, the value from GLC.
"""
import csv
import json
from fractions import Fraction

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

for row in reference:
    n = int(row["power"])
    if row["observable"] == "logZ":
        calculated = float(Fraction(result[row["model"]]["f"][n]))
    else:
        lattice, ten_t = row["model"].split(",")  # for example "fcc,9" for t = 0.9
        run = result[lattice]
        calculated = run["Y"][n-1][run["t"].index(int(ten_t)/10)]

    residual = calculated - float(Fraction(row["source"]))
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
