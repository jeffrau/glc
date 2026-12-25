"""Compare with Misguich and Bernu, Phys. Rev. B 71, 014417 (2005).

The text gives the leading heat capacity per spin, c = (3/2) β² + ... Since c = β² ∂²(ln Z)/∂β²,
this is twice the β² coefficient of ln Z. Fig. 2 shows s/ln 2 from the series s(e) cut
after orders 11 to 15, on the left against e and on the right against T = 1/s'(e), Eq. (2).
"""
import csv
import json
from fractions import Fraction
from math import log
import numpy as np

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

for row in reference:
    order = int(row["power"])
    if row["observable"] == "p1 heat capacity coefficient":
        calculated = 2*result["ln Z"][2]
    else:
        s = np.polynomial.Polynomial(result["s(e)"][:order+1])
        if row["observable"].endswith("temperature"):
            # Find e with s'(e) = 1/T by bisection. The slope falls from e = -0.91, the lower
            # bound on the ground-state energy where the curves end, to zero at e = 0.
            slope = s.deriv()
            low, high = -0.91, 0
            for _ in range(48):
                e = (low + high)/2
                if slope(e) > 1/float(row["x"]):
                    low = e
                else:
                    high = e
        else:
            e = float(row["x"])
        calculated = s(e)/log(2)

    residual = calculated - float(Fraction(row["source"]))
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
