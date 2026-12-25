"""Compare with Brenig and Honecker, Phys. Rev. B 65, 140407(R) (2002), Eqs. (6) and (7).

The paper prints exact fractions for the coefficients of jⁿ in the ground-state energy per spin
and in the energy of a triplet with momentum k,
    E_T(k) = A + B (cos kx + cos ky) + C cos kx cos ky.
GLC gives the amplitude t(x, y) for a triplet to hop by (x, y) squares, and
    E_T(k) = Σ t(x, y) exp[i(kx x + ky y)],
so A = t(0,0), B = 2 t(1,0) and C = 4 t(1,1).
"""
import csv
import json
from fractions import Fraction

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

t = {(x, y): series for (x, y), series in result["hopping"]}
series = {
    "Energy per spin · 1": result["energy"],
    "Triplet dispersion · 1": t[0, 0],
    "Triplet dispersion · cos kₓ + cos kᵧ": [2*c for c in t[1, 0]],
    "Triplet dispersion · cos kₓ cos kᵧ": [4*c for c in t[1, 1]],
}
# Eq. (7) has no longer hops through j⁷.
print("largest longer hop:", max(abs(c) for r in t if max(map(abs, r)) > 1 for c in t[r]))

for row in reference:
    calculated = series[row["observable"]][int(row["power"])]
    residual = calculated - float(Fraction(row["source"]))
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
