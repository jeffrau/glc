"""Compare with Plischke and Zobin, Can. J. Phys. 55, 1125 (1977), Fig. 3.

The figure shows the ratios b_n/b_(n-1) against 1/n for the series
    χ_st = Σ_n b_n(x) (J1/kT)ⁿ,  x = tanh(h/kT),                                          [10]
at eight values of x, curves A to H. The factor 1/kT in front of χ_st drops out. The column x in
reference.csv is the abscissa 1/n.
"""
import csv
import json
from fractions import Fraction
import numpy as np

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

curves = {"field1": 0.2, "field2": 0.4, "field3": 0.6, "field4": 0.7,
          "field5": 0.8, "field6": 0.85, "field7": 0.9}

zero_field = [float(Fraction(c)) for c in result["zero field"]]
x, b = zip([0, zero_field[:5]], *result["field"])
x, b = np.array(x), np.array(b)

def coefficient(n, at):
    """b_n at x = at. The n bonds and two field derivatives of b_n put 2n+2 spins in each term, so
    it is an even polynomial in x of degree 2n+2. It vanishes at saturation, x = ±1. Hence b_n is
    1 - x² times a polynomial of degree n in x², which five values of x determine for n ≤ 4."""
    polynomial = np.polyfit(x**2, b[:, n]/(1 - x**2), n)
    return (1 - at**2) * np.polyval(polynomial, at**2)

for row in reference:
    n = round(1/float(row["x"]))
    if row["observable"] == "zero":
        calculated = zero_field[n]/zero_field[n-1]
    else:
        at = curves[row["observable"]]
        calculated = coefficient(n, at)/coefficient(n-1, at)
    residual = calculated - float(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
