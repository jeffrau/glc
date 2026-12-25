"""Compare with Tag et al., Phys. Scr. 99, 065993 (2024), Eq. (71) and Fig. 3.

Eq. (71), or Eq. (46) of arXiv:2112.14311, gives the grand potential per site through β⁶,
    Ω = -ln(2)/β + JΔ/4 - [h²/2 + J²(Δ² + 2)/32] β + ...,   Ω = -(ln Z)/β.
Its constant JΔ/4 comes from writing the spins as fermions and is not compared. In
reference.csv the model "a,b" is Δ = a/4 and h = b/4 with J = 1, and the values are those of
the printed formula.

Fig. 3 shows the [5/5] Padé approximant in β (P55) of the susceptibility against T. The
rows chi1, chi2, chi3 and chi10 are points read from it for Δ = 0.1, 0.2, 0.3 and 1. They
are not graded, since the coupling and the factor in χ are inferred (see reproduce.py). At low
temperature the curves for Δ = 0.3 and 1 differ from the calculation, by the amounts printed
at the end.
"""
import csv
import json
from fractions import Fraction
import glc

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

curves = {}
for Delta, chi in result["chi"].items():
    curves[f"chi{10*Fraction(Delta)}"] = glc.Series([float(Fraction(c)) for c in chi]).pade(5, 5)

for row in reference:
    if row["x"]:
        T = float(row["x"])
        calculated = curves[row["observable"]].evaluate(1/T)
        residual = calculated - float(row["source"])
        status = "ungraded"
    else:
        Delta, h = (Fraction(int(n), 4) for n in row["model"].split(","))
        log_Z = result["log Z"][f"{Delta},{h}"]
        calculated = -Fraction(log_Z[int(row["power"]) + 1])
        residual = calculated - Fraction(row["source"])
        status = "match" if abs(residual) <= Fraction(row["tolerance"]) else "mismatch"
    row.update(actual=calculated, residual=residual, status=status)

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
graded = [row["status"] for row in reference if row["status"] != "ungraded"]
print(graded.count("match"), "of", len(graded), "coefficients agree")
for name in curves:
    print(name, "largest difference from Fig. 3:",
          max(abs(row["residual"]) for row in reference if row["observable"] == name))
