"""Compare with Oitmaa, Hamer and Zheng, Series Expansion Methods for Strongly Interacting
Lattice Models (Cambridge, 2006), Chapter 7. The names below are those in reference.csv.

chain, per spin. K = βJ and x = K/4.
  pressure, uniform    -βF - ln 2 and kTχ of the ferromagnet in x, Eqs. (7.42) and (7.43)
  pressureK, uniformK  the same in K, Eqs. (7.21) and (7.27)
  staggered            kTχ_s of the antiferromagnet in x, Eq. (7.57)

open1 to open5, open chains of one to five spins, in x. M is the total Sᶻ.
  Z0, Z2               Tr e^(-βH) and Tr M² e^(-βH), Table 7.5
  A0, A2               ln Z0 without its constant n ln 2, and Z2/Z0
  phi0, phi2           what is left of A0 and A2 after subtracting shorter chains
  Z2s, A2s, phi2s      the same for the staggered field, Table 7.7
  trace0, trace2       Tr Pⁿ and Tr Pⁿ M², with P = 4 Σ S_i·S_{i+1}, Table 7.4
  trace2s              Σ_k Tr(Pⁿ⁻ᵏ M_s Pᵏ M_s), Table 7.6

dimer, alternating chain, per dimer, in λ unless noted.
  thermal<β>           ln Z / N at β = 0.5, 1 and 2, Eq. (7.85)
  two<β>, three<β>     λ⁴ terms of two and three dimers, Eqs. (7.82) and (7.84)
  open<β>              λ⁴ term of ln Z for three dimers in a row, Eq. (7.83)
  identity<k>          λᵏ term of Eq. (7.85), expanded in β
  beta<n>              βⁿ term of ln Z / N, Eq. (7.86)
  uniform              ln Z / 2N at λ = 1/4 in β, Eq. (7.87)
  energy               ground-state energy per dimer, Eq. (7.89)
For thermal, two, three and open, reference.csv holds the printed formulas evaluated at that β.

One entry disagrees. Table 7.5 prints 1/4 for the constant term of Z2 of one spin. The trace
of (Sᶻ)² is 1/2, as Table 7.7 has it for the staggered field, so the 1/4 is a misprint.
"""
import csv
import json
from fractions import Fraction
from math import factorial
import numpy as np
from numpy.polynomial import Chebyshev, Polynomial

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

series = {}

# The unit cell has two spins.
ferromagnet, antiferromagnet = result["chain"]["ferromagnet"], result["chain"]["antiferromagnet"]
pressure = [Fraction(c)/2 for c in ferromagnet["log Z"]]
uniform = [Fraction(c)/2 for c in ferromagnet["T chi"]]
series["chain", "pressure"] = pressure
series["chain", "uniform"] = uniform
series["chain", "staggered"] = [Fraction(c)/2 for c in antiferromagnet["T chi"]]
series["chain", "pressureK"] = [c/4**n for n, c in enumerate(pressure)]
series["chain", "uniformK"] = [c/4**n for n, c in enumerate(uniform)]

def exponential(a):
    """Power series of exp(Σ_{n≥1} a_n xⁿ)."""
    z = [Fraction(1)]
    for n in range(1, len(a)):
        z.append(sum(k*a[k]*z[n-k] for k in range(1, n+1))/n)
    return z

def product(a, b):
    return [sum(a[k]*b[n-k] for k in range(n+1)) for n in range(min(len(a), len(b)))]

for spins, runs in enumerate(result["open"], start=1):
    model = f"open{spins}"
    for run, tag in [("ferromagnet", "2"), ("antiferromagnet", "2s")]:
        log_Z = [Fraction(c) for c in runs[run]["log Z"]]
        T_chi = [Fraction(c) for c in runs[run]["T chi"]]
        Z0 = [2**spins * c for c in exponential(log_Z)]
        Z2 = product(Z0, T_chi)
        series[model, "A" + tag], series[model, "Z" + tag] = T_chi, Z2
        if run == "ferromagnet":
            series[model, "A0"], series[model, "Z0"] = log_Z, Z0
            series[model, "trace0"] = [factorial(n)*c for n, c in enumerate(Z0)]
            series[model, "trace2"] = [factorial(n)*c for n, c in enumerate(Z2)]
        else:  # Eq. (7.50)
            series[model, "trace2s"] = [(-1)**n * factorial(n+1) * c for n, c in enumerate(Z2)]

# A chain of n spins contains n - m + 1 chains of m spins, so Φ_n = A_n - 2A_{n-1} + A_{n-2}.
for tag in ("0", "2", "2s"):
    zero = [0]*len(series["open1", "A" + tag])
    A = [zero, zero] + [series[f"open{n}", "A" + tag] for n in range(1, 6)]
    for n in range(1, 6):
        series[f"open{n}", "phi" + tag] = [x - 2*y + z for x, y, z in zip(A[n+1], A[n], A[n-1])]

# Fixed β: fit polynomials in λ to the contributions of two and three dimers.
lam = [x for x, _ in result["fixed beta"]]
increments = np.array([y for _, y in result["fixed beta"]])  # λ, one to three dimers, β
for j, beta in enumerate(["0.5", "1", "2"]):
    two, three = [Chebyshev.fit(lam, increments[:, k, j], 28).convert(kind=Polynomial).coef
                  for k in (1, 2)]
    series["dimer", "two" + beta] = two
    series["dimer", "three" + beta] = three
    series["dimer", "thermal" + beta] = two + three
    series["dimer", "open" + beta] = 2*two + three  # Three dimers in a row hold two pairs.

def interpolate(points):
    """Coefficients of the polynomial through the points (x, y), exactly."""
    total = [0]*len(points)
    for x, y in points:
        term = [y]
        for u, _ in points:
            if u != x:  # Multiply by (λ - u)/(x - u).
                term = [(p - u*q)/(x - u) for p, q in zip([0] + term, term + [0])]
        total = [s + t for s, t in zip(total, term)]
    return total

# Powers of β: the coefficient of βⁿ as a polynomial in λ.
log_Z = {Fraction(weak, 4): [Fraction(c) for c in values]
         for weak, values in result["powers of beta"]}
beta_n = [interpolate([(x, values[n]) for x, values in log_Z.items()]) for n in range(17)]
for n in (2, 3, 4):
    series["dimer", f"beta{n}"] = beta_n[n]
for k in (2, 3, 4):
    series["dimer", f"identity{k}"] = [polynomial[k] for polynomial in beta_n]
series["dimer", "uniform"] = [c/2 for c in log_Z[Fraction(1, 4)]]
series["dimer", "uniform"][1] -= Fraction(3, 4)/2  # The constant 3/4 per strong bond.
series["dimer", "energy"] = result["ground energy"]

for row in reference:
    calculated = Fraction(series[row["model"], row["observable"]][int(row["power"])])
    residual = calculated - Fraction(row["source"])
    if row["arithmetic"] == "float":
        calculated, residual = float(calculated), float(residual)
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= Fraction(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
