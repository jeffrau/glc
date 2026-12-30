"""Printed series across the page break. Ellipses allow one unit of the last digit.
Heat at power n is n(n−1) times the coefficient in log Z.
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
    value = Fraction(result[observable][n])
    residual = value - Fraction(row["source"])
    row.update(actual=value, residual=residual,
               status="match" if abs(residual) <= Fraction(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, rows[0])
    writer.writeheader()
    writer.writerows(rows)
