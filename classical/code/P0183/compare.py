"""Compare with Hsiao and Lin, Physica A 252, 211 (1998), Eqs. (4)-(7).

The paper expands in w = tanh(J/kT), and writes χ = 1 + 2 Σ c_n wⁿ (Eq. 7).
S1 = Σ l g_l wˡ counts closed graphs with l bonds (Eq. 4), so
    S1 = w d/dw [ln Z - ln 2 - 4 ln cosh(J/kT)].
Eq. (3) relates χ to S1 and to the sum S2 + S3 of Eqs. (5) and (6),
    χ = 1 + 8w/(1-7w) - 2(1-w²) S1/(1-7w)² + 8(1+w)² (S2+S3)/(1-7w)².
GLC does not give S2 and S3 separately, so only their sum is compared.
"""
import csv
import json
from fractions import Fraction

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

def times(a, b):
    """Product of two power series."""
    return [sum(a[j]*b[n-j] for j in range(n+1)) for n in range(min(len(a), len(b)))]

def in_w(a):
    """Rewrite a series in J/kT as a series in w, using J/kT = w + w³/3 + w⁵/5 + ..."""
    atanh = [Fraction(n % 2, max(n, 1)) for n in range(len(a))]
    total = [Fraction(0)]*len(a)
    for c in reversed(a):
        total = times(total, atanh)
        total[0] += Fraction(c)
    return total

lnZ = in_w(result["ln Z"])
c = [x/2 for x in in_w(result["T chi"])]
c[0] = Fraction(0)

# ln cosh(J/kT) = w²/2 + w⁴/4 + w⁶/6 + ...
S1 = [n*x - (4 if n and n % 2 == 0 else 0) for n, x in enumerate(lnZ)]

# Solve Eq. (3): 4 (1+w)² (S2+S3) = (1-7w)² c(w) - 4w (1-7w) + (1-w²) S1.
def polynomial(*coefficients):
    return list(coefficients) + [0]*(len(c) - len(coefficients))

right = [x + y + z for x, y, z in zip(times(polynomial(1, -14, 49), c),
                                      polynomial(0, -4, 28),
                                      times(polynomial(1, 0, -1), S1))]
inverse_square = [(-1)**n * (n+1) for n in range(len(c))]  # 1/(1+w)²
S23 = [x/4 for x in times(right, inverse_square)]

series = {"chi": c, "s1": S1, "s23": S23}
for row in reference:
    calculated = series[row["observable"]][int(row["power"])]
    residual = calculated - int(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if residual == 0 else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
