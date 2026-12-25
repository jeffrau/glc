"""Compare with Burkard, Schneider and Sbierski, Phys. Rev. Lett. 136, 056501 (2026).

The paper expands the even moments of the relaxation function in x = J/T, Eq. (5),
    m_{2r} = ∫ dw w²ʳ T A_k(w)/(2πw),  A_k(ω) = 2π (1 - e^{-ω/T}) S(k,ω),  w = ω/J.
This gives m_0 = T χ_k and, with J = 1, m_{2r} = 2T M_{2r-1}. The factor T lowers the power
of β by one. The published values were calculated with the authors' graph data.
"""
import csv
import json
from fractions import Fraction

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

for row in reference:
    run = result[row["model"]]
    power = int(row["power"])
    n = int(row["observable"].removeprefix("m"))  # n = 2r
    if n == 0:
        calculated = run["chi"][power+1]
    else:
        calculated = 2*run["M"][str(n-1)][power+1]

    residual = calculated - float(Fraction(row["source"]))
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
