"""Compare with Knetter, Müller-Hartmann and Uhrig, cond-mat/0009402, Sec. IV and Fig. 6.

With x = J2/J1 and y = J3/J1, the paper states for the triplet energy ω that
    ω(π,0) - ω(0,0) ∝ (x - y)⁶
in leading order. It does not give the factor. With r = J3/J2 = y/x this is x⁶ (1 - r)⁶, so
the x⁶ coefficient divided by its value at r = 0 should be (1 - r)⁶. The table compares the
coefficients of r to r⁶. The one of r⁰ is 1 by construction.
"""
import csv
import json
import numpy as np

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

r = np.array(result["ratio"])
width = np.array(result["width"])  # one row for each r, with the coefficients of x⁰ to x⁶
print("largest difference below order 6:", abs(width[:, :6]).max())

# At order 6 the width is a polynomial of degree 6 in r, fitted here to nine values of r.
sixth = width[:, 6] / width[list(r).index(0), 6]
polynomial = np.polynomial.polynomial.polyfit(r, sixth, 6)

for row in reference:
    calculated = polynomial[int(row["power"])]
    residual = calculated - float(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
