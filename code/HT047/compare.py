"""Eqs. [2.2]–[2.5] and Table 1. Distances are in units of the cubic cell edge."""
import csv
import json
from fractions import Fraction

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    rows = list(csv.DictReader(f))

series = {}
for name, pairs in result.items():
    second, fourth = [0]*10, [0]*10
    for (a, b, c), correlation in pairs:
        if name == "sc":
            r2 = a*a + b*b + c*c
            first_shell, second_shell = 1, 2
        else:
            r2 = Fraction((-a+b+c)**2 + (a-b+c)**2 + (a+b-c)**2, 4)
            first_shell, second_shell = Fraction(3, 4), 1
        values = list(map(Fraction, correlation))
        if r2 == first_shell:
            series[name, "first"] = values
        if r2 == second_shell:
            series[name, "second"] = values
        for n, value in enumerate(values):
            second[n] += r2 * value
            fourth[n] += r2**2 * value
    series[name, "r2"], series[name, "r4"] = second, fourth

for row in rows:
    n, observable = int(row["power"]), row["observable"]
    value = series[row["model"], observable][n]
    residual = value - Fraction(row["source"])
    row.update(actual=value, residual=residual,
               status="match" if abs(residual) <= Fraction(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, rows[0])
    writer.writeheader()
    writer.writerows(rows)
