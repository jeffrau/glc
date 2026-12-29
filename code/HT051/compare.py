"""Compare the vortex and adjacent-pair densities with Eqs. (11) and (12).

Write X = ⟨xxxx⟩, A = ⟨yyxx⟩, B = ⟨xyxy⟩ in site order 1,2,3,4.
A rotation by π/4 in the spin plane gives X = ⟨xxyy⟩ + B + ⟨xyyx⟩.
Spin interchange and reflection of the rhombus give ⟨xxyy⟩ = ⟨xyyx⟩ = A.
Expanding the product of currents gives ⟨j₃₂ j₄₁⟩ = 2(A − B) = X − 3B.
This is the full four-spin combination of Eq. (7), including disconnected terms.
"""
import csv
import json
from fractions import Fraction

with open("result.json") as f:
    data = json.load(f)
with open("reference.csv") as f:
    rows = list(csv.DictReader(f))

# Eq. (5) and energy per spin E = −3 ⟨σˣ₁σˣ₂⟩.
vortex = [Fraction(e)/4 for e in data["energy"]]
vortex[0] += Fraction(1, 2)
# Eq. (7). The long diagonal is the separation between sites 2 and 4.
pairs = [(-30*Fraction(a) + 12*Fraction(b) + 3*j)/32
         for a, b, j in zip(data["short"], data["long"], data["current"])]
pairs[0] += 12/32

for row in rows:
    series = vortex if row["observable"] == "vortex" else pairs
    value = series[int(row["power"])]
    residual = value - Fraction(row["source"])
    row.update(actual=value, residual=residual,
               status="match" if abs(residual) <= Fraction(row["tolerance"]) else "mismatch")
with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, rows[0])
    writer.writeheader()
    writer.writerows(rows)
