"""Compare with Katsura, Yazaki and Takaishi, Can. J. Phys. 55, 1648 (1977), Tables 1–6.

The tables list the polynomials Ω_n(t) = Σ_m Ω_nm tᵐ in Eqs. (4) and (5),
    ln Z = (z/2) ln cosh K + ln cosh C + ln 2 + Σ_n Ω_n(t) cⁿ,  t = tanh K,  c = tanh C,
with z neighbours per site. In reference.csv the power is m. The models m120m0, m120m1, ...
are the rows Ω_0, Ω_2, ... of Table 1, followed by those of Tables 2 to 6.
"""
import csv
import json
from fractions import Fraction
from math import factorial

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

# Lattice, number of neighbours z, and number of rows in each table.
tables = [("square", 4, 14), ("simple cubic", 6, 12), ("bcc", 8, 10),
          ("fcc", 12, 9), ("diamond", 4, 11), ("triangular", 6, 9)]
rows = [(lattice, z, 2*i) for lattice, z, length in tables for i in range(length)]

# atanh_power[k][n] is the coefficient of tⁿ in Kᵏ, with K = atanh t = t + t³/3 + t⁵/5 + ...
# The same numbers turn powers of C into powers of c.
size = 25  # powers 0 to 24, the highest order in reproduce.py
atanh = [Fraction(n % 2, max(n, 1)) for n in range(size)]
atanh_power = [[Fraction(n == 0) for n in range(size)]]
for k in range(1, size):
    atanh_power.append([sum(atanh_power[-1][j]*atanh[n-j] for j in range(n)) for n in range(size)])

for row in reference:
    lattice, z, n = rows[int(row["model"].removeprefix("m120m"))]
    m = int(row["power"])
    # The coefficient of Kⁱ Cᵏ in ln Z is the kth field derivative divided by k!.
    calculated = sum(Fraction(result[lattice][str(k)][i])/factorial(k)
                     * atanh_power[i][m]*atanh_power[k][n]
                     for k in range(0, n+1, 2) for i in range(m+1))
    # Take out (z/2) ln cosh K = (z/2) (t²/2 + t⁴/4 + ...). The term ln cosh C has no power of t.
    if n == 0 and m % 2 == 0:
        calculated -= Fraction(z, 2*m)
    residual = calculated - Fraction(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if residual == 0 else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
