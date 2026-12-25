"""Compare with Repetowicz, Grimm and Schreiber, arXiv:cond-mat/9901001 (1999), Tables 5 and 6.

The tables list g_n in Eq. (2.3),
    ln Z = N ln 2 + M ln cosh(J/kT) + N Σ_n g_n wⁿ,  w = tanh(J/kT),
for N vertices and M edges. All these tilings have M = 2N.
"""
import csv
import json
from fractions import Fraction

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

g = {}
for name, run in result.items():
    # Substitute J/kT = w + w³/3 + w⁵/5 + ... in log Z per vertex.
    log_Z = [Fraction(c) for c in run["log Z"]]
    in_w = [Fraction(0)]*len(log_Z)
    for c in reversed(log_Z):
        in_w = [c] + [sum(in_w[n-k]/k for k in range(1, n+1, 2)) for n in range(1, len(log_Z))]
    for n in range(4, len(log_Z), 2):
        g["tile" + name.lower(), n] = in_w[n] - Fraction(2, n)  # ln cosh(J/kT) = w²/2 + w⁴/4 + ...

for row in reference:
    calculated = g[row["model"], int(row["power"])]
    residual = calculated - Fraction(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= Fraction(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
