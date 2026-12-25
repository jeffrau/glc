"""Compare with McKenzie, Can. J. Phys. 57, 1239 (1979), Tables 2–8.

With q neighbours per site, Eq. (1) writes ln Z per site as
    ln Z = ln 2 + (q/2) ln cosh βJ + ln cosh βmH + Σ_nm a_mn τᵐ vⁿ,  v = tanh βJ,  τ = tanh βmH.
The tables list n·a_mn. In reference.csv the power is n. The models m129m0 to m129m4 are the
rows m = 0, 2, 4, 6, 8 of Table 2, m129m5 to m129m9 those of Table 3, and so on. The model
m129s0f10 is the row m = 10 of Table 2, m129s1f10 that of Table 3, and so on.

In Table 8 the entry n = 13, m = 2 is printed as 548 550 30 548, with a gap where a digit is
missing. In an infinite field ln Z = βmH + (q/2)βJ, so each column adds up to (q/2)(-1)ⁿ⁻¹.
The missing digit is therefore a zero, as in reference.csv.
"""
import csv
import json
from fractions import Fraction
from math import factorial

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

# Lattice and number of neighbours q in Tables 2 to 8.
tables = [("triangular", 6), ("square", 4), ("fcc", 12), ("bcc", 8),
          ("simple cubic", 6), ("diamond", 4), ("hypercubic", 8)]

# atanh_power[k][n] is the coefficient of vⁿ in (βJ)ᵏ, with βJ = atanh v = v + v³/3 + v⁵/5 + ...
# The same numbers turn powers of βmH into powers of τ.
size = 25  # powers 0 to 24, the highest order in reproduce.py
atanh = [Fraction(n % 2, max(n, 1)) for n in range(size)]
atanh_power = [[Fraction(n == 0) for n in range(size)]]
for k in range(1, size):
    atanh_power.append([sum(atanh_power[-1][j]*atanh[n-j] for j in range(n)) for n in range(size)])

for row in reference:
    label = row["model"].removeprefix("m129")
    if label.startswith("m"):
        table, i = divmod(int(label[1:]), 5)
        m = 2*i
    else:
        table, m = map(int, label[1:].split("f"))
    lattice, q = tables[table]
    n = int(row["power"])
    # The coefficient of (βJ)ⁱ (βmH)ᵏ in ln Z is the kth field derivative divided by k!.
    a = sum(Fraction(result[lattice][str(k)][i])/factorial(k)
            * atanh_power[i][n]*atanh_power[k][m]
            for k in range(0, m+1, 2) for i in range(n+1))
    # Take out (q/2) ln cosh βJ = (q/2) (v²/2 + v⁴/4 + ...). The term ln cosh βmH has no power of v.
    if m == 0 and n % 2 == 0:
        a -= Fraction(q, 2*n)
    calculated = n*a
    residual = calculated - int(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if residual == 0 else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
