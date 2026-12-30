"""Eqs. [9.1]–[9.7] list log Z and C/k per site and half the transverse Pauli variance.
Ellipses allow one unit of the last digit. Heat and log Z are dependent series.
"""
import csv
import json
from fractions import Fraction

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    rows = list(csv.DictReader(f))

for row in rows:
    n, observable = int(row["power"]), row["observable"]
    value = Fraction(result[row["model"]][observable][n]) / (2 if observable == "Y" else 1)
    residual = value - Fraction(row["source"])
    row.update(actual=value, residual=residual,
               status="match" if abs(residual) <= Fraction(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, rows[0])
    writer.writeheader()
    writer.writerows(rows)
