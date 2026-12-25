"""Compare with Yao, Loh, Carlson and Ma, Phys. Rev. B 78, 024428 (2008), Eq. (41).

The paper gives the entropy per unit cell of the loop gas,
    s = ln W / V = 2 ln 2 + x⁶ + 3x¹⁰ - (3/2) x¹² + ...
The honeycomb Ising model has Z = (cosh K)^(3V) W with x = tanh K, so
    s = ln Z / V - 3 ln cosh K.
Eq. (43) prints this with 2^V, where Eq. (40) for W has the correct 2^(2V) for two sites per
cell. GLC leaves out the constant 2 ln 2 and gives ln Z in powers of K.
"""
import csv
import json
from fractions import Fraction

with open("result.json") as f:
    log_Z = [Fraction(c) for c in json.load(f)]
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

N = 12
# Insert K = atanh x = x + x³/3 + x⁵/5 + ...
K = [Fraction(n % 2, max(n, 1)) for n in range(N + 1)]
s = [Fraction(0)]*(N + 1)
power = [Fraction(1)] + [Fraction(0)]*N  # Kᵐ in powers of x
for c in log_Z:
    s = [a + c*b for a, b in zip(s, power)]
    power = [sum(power[j]*K[n-j] for j in range(n + 1)) for n in range(N + 1)]
# Subtract 3 ln cosh K = -(3/2) ln(1 - x²) = 3 (x²/2 + x⁴/4 + x⁶/6 + ...).
for n in range(2, N + 1, 2):
    s[n] -= Fraction(3, n)

for row in reference:
    calculated = s[int(row["power"])]
    residual = calculated - Fraction(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= Fraction(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")

# The paper has no other terms through x¹².
print("s - 2 ln 2 =", " + ".join(f"({c}) x^{n}" for n, c in enumerate(s) if c))
# Each loop bond is a down spin, so Eq. (42) is m_b = 3 - 2 x ds/dx for the three b spins of a cell.
# The paper quotes m_b ≈ 0.12(1) at x = 1/2. That is the value of x ds/dx, not of m_b.
density = sum(n*c/2**n for n, c in enumerate(s))
print("At x = 1/2: x ds/dx =", density, "and m_b =", float(3 - 2*density))
