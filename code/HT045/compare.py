"""Tables A1–A2. A moment with printed index n multiplies K^(n+1).
The fluctuation columns c and d start at K^0. Dots allow one last displayed unit.
"""
import csv
import json
from fractions import Fraction

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    rows = list(csv.DictReader(f))

series = {}
for name, run in result.items():
    series[name, "c"] = list(map(Fraction, run["c"]))
    series[name, "d"] = [-float(x)/2 for x in run["fourth"]]
    second, fourth = [0]*10, [0]*10
    for (a, b, _), correlation in run["pairs"]:
        r2 = a*a + b*b + (a*b if name == "triangle" else 0)
        for n, c in enumerate(correlation[:10]):
            second[n] += r2 * Fraction(c)
            fourth[n] += r2**2 * Fraction(c)
    series[name, "r2"], series[name, "r4"] = second, fourth

for row in rows:
    n, observable = int(row["power"]), row["observable"]
    value = series[row["model"], observable][n]
    number = float if observable == "d" else Fraction
    residual = value - number(row["source"])
    row.update(actual=value, residual=residual,
               status="match" if abs(residual) <= number(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, rows[0])
    writer.writeheader()
    writer.writerows(rows)
