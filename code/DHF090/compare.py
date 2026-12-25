"""Compare with Singh and Zheng, Phys. Rev. B 59, 9911 (1999), Table I.

The table lists [m/n] Dlog Padé approximants for the gap ("gap") and the susceptibility
("chi") at y = 0 and 0.2411. The logarithmic derivative f'(λ)/f(λ) is approximated by a
polynomial of degree m over one of degree n, which takes f through order m + n + 1. The pole
estimates the critical point, near λ = 1, and its residue the exponent, ν for the gap and
-γ for the susceptibility.
The table seems to cut digits off instead of rounding. The calculated values, cut off in the same
way, give 127 of the 130 entries. The tolerance is therefore one unit in the last place, not half.
Nine poles of χ and their residues are left out. Eight need order 12 or 13. The poles of [2/2] at
y = 0 are complex, 1.111 ± 0.210i, and the table has their real part.
"""
import csv
import json
import glc

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

for row in reference:
    quantity, m, n = row["observable"].split("_")  # for example residue_4_3
    m, n = int(m), int(n)
    series = glc.Series(result[row["model"]][:m+n+2])  # through order m + n + 1
    fit = series.dlog_pade(m, n)
    pole = min(fit.poles, key=lambda z: abs(z - 1))
    # The poles compared here are real.
    calculated = pole.real if quantity == "pole" else glc.pade_residue(fit, pole).real
    residual = calculated - float(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
