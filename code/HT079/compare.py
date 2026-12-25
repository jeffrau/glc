"""Compare with Kuz'min, Philos. Mag. Lett. 99, 338 (2019), Table 1.

The magnetization is M = χH - χ₃H³ + ... for N spins, and with x = J/kT, Eqs. (3) and (4) are
    χ  = (N g² μ_B²/4kT) Σ_n a_n xⁿ/(2ⁿ n!),
    χ₃ = (N g⁴ μ_B⁴/48(kT)³) Σ_n b_n xⁿ/(2ⁿ n!).
The table lists the integers a_n and b_n. The power in reference.csv is n.
"""
import csv
import json
from fractions import Fraction
from math import factorial

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

for row in reference:
    n = int(row["power"])
    # With h = g μ_B H and D_k the kth derivative of log Z per spin with respect to h at h = 0,
    # M/(N g μ_B) = (1/β)(D_2 h + D_4 h³/6), so χ is D_2/β and χ₃ is -D_4/6β in these units.
    # Then a_n belongs to βⁿ⁺² in D_2 and b_n to βⁿ⁺⁴ in D_4, and 48/6 = 8.
    if row["observable"] == "a":
        D = Fraction(result[row["model"]]["second"][n+2])
        calculated = 4 * 2**n * factorial(n) * D
    else:
        D = Fraction(result[row["model"]]["fourth"][n+4])
        calculated = -8 * 2**n * factorial(n) * D
    residual = calculated - int(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if residual == 0 else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
