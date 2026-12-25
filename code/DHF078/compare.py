"""Compare with Müller and Mikeska, J. Phys.: Condens. Matter 12, 7633 (2000), Eq. (2).

The paper prints the triplet energy through third order as a sum of cos(l q). With X = J1,
Y = J2 - J1/2 and J = 1 it reads
    ω(q) = 1 - X²/4 (1 + Y + X/2) + 3/8 Y² (2 + Y)
           + [Y - X²/4 (1 + Y + X/2) - Y³/4] cos q
           - Y²/4 (1 + Y + X) cos 2q + Y³/8 cos 3q.
The row cos0_X1_Y2 is the coefficient of X Y² in the term without q, and so on. That one is
absent from the printed formula, so its reference value is zero. GLC gives 3/8, as if the first
line ended in 2 + J2 + J1/2 and not in the printed 2 + J2 - J1/2.

GLC gives hopping amplitudes t_r over r dimers, with ω(q) = Σ_r t_r cos(qr), at Y = 1.
"""
import csv
import json
import re
import numpy as np

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

X = [float(x) for x in result]
for row in reference:
    l, i, _ = map(int, re.findall(r"\d+", row["observable"]))
    n = int(row["power"])
    # Coefficient of cos(l q) at order n for each X. Its power Xⁱ comes with Y^(n-i).
    values = [sum(t[n] for r, t in hopping if abs(r) == l) for hopping in result.values()]
    calculated = np.polynomial.Polynomial.fit(X, values, n).convert().coef[i]
    residual = calculated - float(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
