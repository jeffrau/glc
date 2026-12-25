"""Compare with Kramers and Wannier, Phys. Rev. 60, 263 (1941), Eqs. (41), (43) and (45).

With λ the partition function per spin and k = exp(K), the paper prints
    λ = 2 (1 + K² + 4/3 K⁴ + ...)                                                   (41)
    λ = k² (1 + k⁻⁸ + 2k⁻¹² + ...)  at low temperature                               (43)
    λ/cosh 2K = 2 (1 - κ² - 4κ⁴ - ...),  κ = sinh 2K/(2 cosh² 2K).                   (45)
Each bracket is compared, in powers of K, 1/k and κ.
"""
import csv
import json
from fractions import Fraction
from math import factorial

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

def in_v(a):
    """Rewrite a series in K as a series in v = tanh K, using K = v + v³/3 + v⁵/5 + ..."""
    total = [Fraction(0)]*len(a)
    for c in reversed(a):  # Multiply by K and add the next coefficient.
        total = [c] + [sum(total[n-j]/j for j in range(1, n+1, 2)) for n in range(1, len(a))]
    return total

def exponential(a):
    """exp of the power series a, which has no constant term."""
    c = [1]
    for n in range(1, len(a)):
        c.append(sum(j*a[j]*c[n-j] for j in range(1, n+1)) / n)
    return c

def times(a, b):
    """Product of two power series."""
    return [sum(a[j]*b[n-j] for j in range(n+1)) for n in range(min(len(a), len(b)))]

def divide(a, b):
    """Power series a/b."""
    c = []
    for n in range(len(a)):
        c.append((a[n] - sum(c[n-j]*b[j] for j in range(1, n+1))) / b[0])
    return c

series = {}

# GLC's series leaves out the constant ln 2, so this is ln(λ/2).
log_Z = [Fraction(c) for c in result["log Z"]]
bracket = exponential(log_Z)
series["sq_ising", "partition"] = bracket

# At high temperature λ = 2 cosh²K Φ(tanh K), where Φ counts closed graphs by their length.
# At low temperature λ = k² Φ(k⁻²). The graphs are now the walls between up and down spins,
# which lie on the dual lattice, again a square lattice. So Φ is found from the high-temperature
# series, with ln cosh K = v²/2 + v⁴/4 + v⁶/6 + ... for v = tanh K.
log_Phi = in_v(log_Z)
for n in range(2, len(log_Phi), 2):
    log_Phi[n] -= Fraction(2, n)
series["sq_ising", "dual"] = {2*n: c for n, c in enumerate(exponential(log_Phi))}

# Expand λ/(2 cosh 2K) and κ in K. Then take off one power of κ = K + ... at a time.
sinh = [Fraction(2**n * (n % 2), factorial(n)) for n in range(len(log_Z))]
cosh = [Fraction(2**n * (1 - n % 2), factorial(n)) for n in range(len(log_Z))]
kappa = [c/2 for c in divide(sinh, times(cosh, cosh))]
rest = divide(bracket, cosh)
power = [1] + [0]*(len(log_Z) - 1)  # κⁿ, starting from n = 0
unified = []
for n in range(len(log_Z)):
    unified.append(rest[n])
    rest = [r - unified[n]*p for r, p in zip(rest, power)]
    power = times(power, kappa)
series["sq_ising", "unified"] = unified

for row in reference:
    calculated = series[row["model"], row["observable"]][int(row["power"])]
    residual = calculated - Fraction(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if residual == 0 else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
