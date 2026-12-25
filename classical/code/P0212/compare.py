"""Compare with Oitmaa and Velgakis, J. Phys. A 19, L553 (1986), Table 2.

The table lists a_mn in
    ln Z = ln 2 + 2 ln cosh K1 + 2 ln cosh K2 + Σ a_mn v1^m v2^n,  v1 = tanh K1, v2 = tanh K2.   (2)
Through m + n = 11 they come from ln Z. Four kinds of higher terms come from the correlations
C(r) = <σ_0 σ_r> of the square lattice with one coupling, as a series in v = tanh K:
    a_m0 = a_0m   With J1 = 0 the diagonal bonds form two separate square lattices.
    a_m1          One diagonal bond. ∂(ln Z)/∂K2 = 2 C(1,1) at K2 = 0.
    a_2n          Two nearest-neighbour bonds between those two lattices.
In reference.csv m175m0 to m175m12 hold n = 0 to 12, and m175m13 holds n = 14. The power is m.
"""
import csv
import json
from fractions import Fraction

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

def in_v(series):
    """Rewrite a series in K as a series in v = tanh K, using K = v + v³/3 + v⁵/5 + ..."""
    total = [Fraction(0)]*len(series)
    for c in reversed(series):  # Multiply by K and add the next coefficient.
        total = [c] + [sum(total[n-j]/j for j in range(1, n+1, 2)) for n in range(1, len(series))]
    return total

def fit(values):
    """Coefficients of the polynomial in r with the given values at r = 0, 1, 2, ..."""
    total = [Fraction(0)]*len(values)
    for r, value in enumerate(values):
        term = [Fraction(value)]
        for s in range(len(values)):
            if s != r:  # Multiply by (x-s)/(r-s).
                term = [(low - s*high)/(r-s) for low, high in zip([0] + term, term + [0])]
        total = [x + y for x, y in zip(total, term)]
    return total

# ln Z as a table of powers of K1 (rows) and K2 (columns), with K2 = r K1.
runs = result["ln Z"]
order = len(runs[0]) - 1
table = [[Fraction(0)]*(order+1) for _ in range(order+1)]
for n in range(order+1):
    for j, c in enumerate(fit([run[n] for run in runs[:n+1]])):
        table[n-j][j] = c
# Change both variables to v1 and v2.
table = [in_v(row) for row in table]
table = [in_v(column) for column in zip(*table)]  # Now the first index is n.
a = {(m, n): table[n][m] for n in range(order+1) for m in range(order+1-n)}
# Subtract 2 ln cosh K1 = v1² + v1⁴/2 + v1⁶/3 + ... and the same for K2. With exact fractions GLC
# leaves ln 2 out of the series.
for m in range(2, order+1, 2):
    a[m, 0] -= Fraction(2, m)
    a[0, m] -= Fraction(2, m)

# Correlations of σ = 2Sᶻ in powers of K = 1/4kT, then of v.
C = {(x, y): in_v([4**(n+1) * Fraction(c) for n, c in enumerate(series)])
     for (x, y, _), series in result["correlations"]}

extra = {}
# d(ln Z)/dK = 2 C(1,0). With dv/dK = 1 - v² this gives Σ m a_m0 v^(m-1) = 2 [C(1,0) - v]/(1 - v²).
for m in range(2, 15):
    extra[m, 0] = extra[0, m] = Fraction(2, m) * (sum(C[1, 0][m-1::-2]) - (m % 2 == 0))
for m in range(1, 14):
    extra[m, 1] = 2*C[1, 1][m]
# Two nearest-neighbour bonds contribute C(r) C(r'), where r and r' are the distances between
# their ends on the two diagonal lattices. In lattice vectors r' - r is (0,0), (1,0), (0,1) or
# (1,1), up to signs. The sum over r counts each pair twice, and there are two bonds per site.
# At n = 0 it would only pair a bond with itself.
for n in range(1, 13):
    extra[2, n] = sum(C[x, y][k] * C[x+dx, y+dy][n-k] for x, y in C
                      for dx, dy in [(0, 0), (1, 0), (0, 1), (1, 1)] if (x+dx, y+dy) in C
                      for k in range(n+1))
# Both routes must give the same terms through order 11.
assert all(extra[key] == a[key] for key in extra if key in a)
a.update(extra)

for row in reference:
    n = int(row["model"].removeprefix("m175m"))
    calculated = a[int(row["power"]), 14 if n == 13 else n]
    residual = calculated - Fraction(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if residual == 0 else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
