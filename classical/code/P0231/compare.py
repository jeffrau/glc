"""Compare with Hunter, Jenkins and Tinsley, J. Phys. A 23, 4547 (1990), Tables 3 and 4.

The tables give kTχ = Σ b_n Kⁿ and C/k = Σ c_n Kⁿ per site, with coefficients that are
polynomials in X = S(S+1) and Y = S'(S'+1), for example on the square lattice
    b₂ = (2/135) XY [17(X + Y) - 3].
In reference.csv the model "sq21" with observable "chi" and power 2 is the coefficient of
X²Y in this b₂. The term b₀ = (X + Y)/6 of free spins is not compared.
"""
import csv
import json
from fractions import Fraction
import numpy as np

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

# Every term for n > 0 needs spins from both sublattices, and through the orders used here
# no power of X or Y is above three. That leaves nine terms XʳYˢ, found from ten pairs of spins.
powers = [(r, s) for r in (1, 2, 3) for s in (1, 2, 3)]

for row in reference:
    lattice, r, s = row["model"][:-2], int(row["model"][-2]), int(row["model"][-1])
    n = int(row["power"])
    terms, values = [], []
    for run in result[lattice]:
        X, Y = run["S_B"]*(run["S_B"] + 1), run["S_A"]*(run["S_A"] + 1)
        terms.append([X**i * Y**j for i, j in powers])
        if row["observable"] == "chi":
            values.append(run["T chi"][n])
        else:
            values.append(n*(n-1) * run["log Z"][n])  # C/k = β² ∂²(log Z)/∂β²
    polynomial = np.linalg.lstsq(np.array(terms), np.array(values))[0]

    calculated = polynomial[powers.index((r, s))]
    residual = calculated - float(Fraction(row["source"]))
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
