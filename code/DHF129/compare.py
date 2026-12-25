"""Compare with Chen, Wang and Wang, cond-mat/0609269, Eq. (16) for the ferrimagnetic state.

The energy per rung over J⊥ is -1 + c' + (Jeff + J'eff)/4, because neighbouring doublets have
⟨τ_i·τ_j⟩ = 1/4. With a, b, c, d for J1, J2, J×, J×' in units of J⊥, Eqs. (8), (11), (12), (14) give
    Jeff  = (a + 16b - 4c - 4d)/9 - (4/243)[(a + 4b - 4c - d)² + (a + 4b - c - 4d)²]
            + (8/243)(a + b - c - d)²
    J'eff = -(8/243)(a + 4b - c - 4d)(a + 4b - 4c - d)
    c'    = -(4/81)(a + b - c - d)² - (1/81)[(a + 4b - 4c - d)² + (a + 4b - c - 4d)²]
The reference file has the expanded polynomial. "ab" is the coefficient of a b, "aa" that of a².
"""
import csv
import json
from fractions import Fraction

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

energy = result["energy"]
# Without the Zeeman energy -h/2 of a doublet with Sᶻ = 1/2.
coefficient = {"1": energy["a"][0] + result["field"]/2}
for name in "abcd":
    coefficient[name] = energy[name][1]
    coefficient[2*name] = energy[name][2]
for x, y in ["ab", "ac", "ad", "bc", "bd", "cd"]:
    # With both couplings at 1 the second-order energy is xx + yy + xy.
    coefficient[x + y] = energy[x + y][2] - energy[x][2] - energy[y][2]

for row in reference:
    calculated = coefficient[row["observable"]]
    residual = calculated - float(Fraction(row["source"]))
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
