"""Compare with Plaindoux, Phys. Lett. A 49, 1 (1974), Eqs. (3) and (4).

With X = S(S+1)/3, the paper prints
    <ω⁶>_zz = (128/175) X J⊥² (1 - cos k) {4 J⊥⁴ (6792 X² - 1011 X² + 47)
        + 2 J∥² J⊥² (12228 X² - 1199 X - 27) + J∥⁴ (9696 X² - 2168 X + 111)
        - 350 X J⊥² [2 J⊥² (52 X - 3) + J∥² (26 X + 1)] cos k + 14000 X² J⊥⁴ cos² k},
    <ω⁶>_xx = (64/175) X {14 J⊥⁶ (3092 X² - 486 X + 22) + J∥² J⊥⁴ (29392 X² - 3236 X - 153)
        + 5 J∥⁴ J⊥² (7832 X² - 1136 X + 57) + 50 J∥⁶ (216 X² - 30 X + 1)
        - 2 J∥ J⊥ [2 J⊥⁴ (21061 X² - 2188 X + 51) + 2 J∥⁴ (7824 X² - 592 X + 9)
                   + 25 J∥² J⊥² (1962 X² - 192 X + 5)] cos k
        + 700 J⊥² X [3 J⊥⁴ (4X - 1) + 2 J∥² J⊥² (37 X + 2) + 6 J∥⁴ (14 X - 1)] cos² k
        - 28000 J∥³ J⊥³ X² cos³ k}.
reference.csv holds these evaluated at J⊥ = 1 and J∥ = Δ, with k in units of π/4.

The zz values disagree wherever k ≠ 0. With -1011 X in place of -1011 X² they all agree, and
Eq. (3) reduces to the paper's own Eq. (5) for the spin-1/2 XY chain and Eq. (8) for J∥ = J⊥.
As printed it does not.
"""
import csv
import json
from fractions import Fraction
from math import cos, pi

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

corrected = 0
for row in reference:
    calculated = result[row["model"]]
    source = float(Fraction(row["source"]))
    residual = calculated - source
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")
    if row["status"] == "mismatch":
        X = float(row["spin"])*(float(row["spin"]) + 1)/3
        source += 128/175*X*(1 - cos(pi/4*int(row["k"]))) * 4*1011*(X*X - X)  # -1011 X in Eq. (3)
        corrected += abs(calculated - source) <= float(row["tolerance"])

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
print(corrected, "of the values that disagree would agree with -1011 X in Eq. (3)")
