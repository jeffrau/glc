"""Compare with Rojas, de Souza and Moura-Melo, Physica A 373, 324 (2007).

The paper divides the partition function per site by its infinite-temperature value 2S+1.
With y = 1/[S(S+1)] and J = S(S+1) J', Eq. (15) is
    Z = 1 + Σ_n z_n(y) (2 B_2n)² (J/kT)²ⁿ / (2n)!,
where B_2n are the Bernoulli numbers. The paper's A_{0,2n} is -2 B_2n by Eq. (13).
Eqs. (16)-(19) and (42)-(44) print the polynomials z_n(y) for n = 1 to 7. reference.csv holds
their values at y = 4/3, 1/2 and 4/15 (S = 1/2, 1 and 3/2) with power = 2n. The rows are
named nn.
"""
import csv
import json
from fractions import Fraction
from math import factorial

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

bernoulli = {2: Fraction(1, 6), 4: Fraction(-1, 30), 6: Fraction(1, 42), 8: Fraction(-1, 30),
             10: Fraction(5, 66), 12: Fraction(-691, 2730), 14: Fraction(7, 6)}

series = {}
for model, y in [("chain1", Fraction(4, 3)), ("chain2", Fraction(1, 2)),
                 ("chain3", Fraction(4, 15))]:
    # GLC leaves out ln(2S+1). Since J'/kT = y J/kT, the coefficient of (J/kT)ⁿ gets a factor yⁿ.
    ln_Z = [Fraction(c) * y**n for n, c in enumerate(result[model])]
    # Exponentiate, using n Z_n = Σ_k k (ln Z)_k Z_(n-k).
    Z = [Fraction(1)]
    for n in range(1, len(ln_Z)):
        Z.append(sum(k*ln_Z[k]*Z[n-k] for k in range(1, n+1)) / n)
    series[model] = {n: Z[n] * factorial(n) / (2*bernoulli[n])**2 for n in range(2, len(Z), 2)}
    series[model][0] = Z[0]

for row in reference:
    calculated = series[row["model"]][int(row["power"])]
    residual = calculated - Fraction(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if residual == 0 else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
