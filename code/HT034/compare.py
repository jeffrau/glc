"""Compare with Bühler, Löw and Uhrig, Phys. Rev. B 64, 024428 (2001), Tables I–IV.

    C = Σ a_{n,k,l} αᵏ δˡ (βJ)ⁿ   in Tables I and III,
    χ = (1/T) Σ a_{n,k,l} αᵏ δˡ (βJ)ⁿ   in Tables II and IV.
Tables I and II have n ≤ 10. Tables III and IV have n > 10 and α = 0.
The coefficients follow from the series at the sampled α and δ by solving linear equations.
"""
import csv
import json
from fractions import Fraction

import numpy as np

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

def polynomials(samples, powers, observable):
    """Coefficients of αᵏ δˡ for each (k, l) in powers and for every order in β."""
    equations = np.array([[s["alpha"]**k * s["delta"]**l for k, l in powers] for s in samples], dtype=float)
    values = np.array([s[observable] for s in samples])
    # At large δ the powers up to δ¹⁸ span many decades. Dividing each equation by its largest
    # term keeps the solution accurate.
    size = abs(equations).max(axis=1, keepdims=True)
    return dict(zip(powers, np.linalg.solve(equations/size, values/size)))

general = [(k, 2*j) for j in range(6) for k in range(11 - 2*j)]
unfrustrated = [(0, 2*j) for j in range(10)]
tables = {}
for name, observable in [("C", "C"), ("Tchi", "T chi")]:
    tables[name, "any alpha"] = polynomials(result["general"], general, observable)
    tables[name, "alpha = 0"] = polynomials(result["unfrustrated"], unfrustrated, observable)

for row in reference:
    # The names are like "C alpha^2 delta^4".
    name, alpha, delta = row["observable"].split()
    powers = int(alpha.split("^")[1]), int(delta.split("^")[1])
    n = int(row["power"])
    calculated = tables[name, "any alpha" if n <= 10 else "alpha = 0"][powers][n]
    residual = calculated - float(Fraction(row["source"]))
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
