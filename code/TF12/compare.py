"""Compare with Oitmaa and Plischke, J. Phys. C 9, 2093 (1976), Eqs. (11) to (13).

The paper prints the coefficients of Kʳ hᵖ in Y, with K = βJ/4 and h = βΓ/2. In the reference
file h0, h2, ... are the powers of h and `power` is r. GLC gives the coefficients of βⁿ at
fixed η = h/K, which collect all the terms with r + p = n,
    Y_n(η) = Σ_p (coefficient of Kⁿ⁻ᵖ hᵖ) ηᵖ.
Only even p occur. Without exchange Y = 1, so p is at most n - 1.

Five printed entries are wrong. The others that disagree are off in the last digits.
  sc K h⁴          24, where Eq. (14) gives 2.4. The decimal point is missing.
  sc K⁵ h²         -6312.91486, calculated -6312.914286. A digit 2 seems to be missing.
  bcc K⁶           115250.4880. The Ising series in tanh K, 1 + 8v + 56v² + 392v³ + 2648v⁴
                   + 17864v⁵ + 118760v⁶, gives 115250.48889.
  bcc, fcc K² h⁸   too large by z(z-1)/15120, for z neighbours. Eq. (15) gives 47z(z-1)/175.
"""
import csv
import json
from math import factorial
import numpy as np

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

Y = {}  # Y[lattice, p, r] is the coefficient of Kʳ hᵖ
for lattice, series in result.items():
    for r, coefficient in enumerate(series["0"]):
        Y[lattice, 0, r] = coefficient
    # Fit a polynomial in η². In terms of Pauli matrices H has integer coefficients, and the
    # normalized trace of a product of them is 0, ±1 or ±i. So n! times a coefficient of order
    # n is an integer. Rounding to it removes the numerical error.
    eta = np.array([float(ratio) for ratio in series])
    for n in range(3, len(series["1"])):
        integers = np.rint([factorial(n)*values[n] for values in series.values()])
        degree = (n - 1)//2
        fit = np.rint(np.polynomial.polynomial.polyfit(eta**2, integers, degree))
        for j in range(1, degree + 1):
            Y[lattice, 2*j, n - 2*j] = fit[j]/factorial(n)

# Each site needs an even number of factors Sᶻ. With one or two factors K, only two distinct
# sites joined by one bond, or by an open path of two bonds, are possible. There are z/2 and
# z(z-1)/2 of them per site for z neighbours, and one of each on the chain.
for lattice, z in [("sc", 6), ("bcc", 8), ("fcc", 12)]:
    for p in [2, 4, 6, 8]:
        Y[lattice, p, 1] = z/2 * Y["chain", p, 1]
        Y[lattice, p, 2] = z*(z - 1)/2 * Y["chain", p, 2]

for row in reference:
    p = int(row["observable"].removeprefix("h"))
    calculated = Y[row["model"], p, int(row["power"])]
    residual = calculated - float(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
