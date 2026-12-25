"""Compare with Dalton and Wood, Proc. Phys. Soc. 90, 459 (1967), Appendices 2 and 3.

Per spin, with K = 2J/kT,
    log Z = log 2 + Σ e_r(η) Kʳ,   kT χ/m² = 1 + Σ b_r(η) Kʳ.
Eqs. (A10) and (A11) give e_r and b_r for any lattice, in terms of η, the coordination number q
and the numbers per site of closed graphs (triangles, squares, pentagons, and pairs of triangles
with a common side). reference.csv has their values.
The model "bcc,3" there is the bcc lattice at η = 3/4, and 1, 2 and 3 are the chain, square and
simple cubic lattices.
"""
import csv
import json
from fractions import Fraction

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

for row in reference:
    series, r = result[row["model"]], int(row["power"])
    if row["observable"] == "logZ":
        calculated = Fraction(series["log Z"][r])
    else:  # χ starts at 1/kT, so kT χ at order r is the coefficient r + 1.
        calculated = Fraction(series["chi"][r+1])
    residual = calculated - Fraction(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if residual == 0 else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
