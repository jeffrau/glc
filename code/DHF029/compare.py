"""Compare with Elstner and Singh, Phys. Rev. B 57, 7740 (1998), Tables 1 and 2.

Per dimer, with J⊥ = 1, λ = J∥/J⊥ and Z₀ = 1 + 3 exp(-β), the tables give
    χ    = (1/12) Σ_n (-λ)ⁿ χ_n(β) / (12ⁿ n!),
    ln Z = ln Z₀ + Σ_n (-λ)ⁿ f_n(β) / (12ⁿ n!),
where χ_n and f_n are sums of c_kl βᵏ Z₀⁻ˡ. All 501 integers c_kl are in tables.csv.

GLC gives the coefficients of λⁿβᵐ through β¹¹ for ln Z and β¹⁰ for χ. These are linear
combinations of the c_kl.
  k1_l0 etc.  For n ≤ 2 in χ and n ≤ 3 in ln Z there are enough powers of β to solve for every
              c_kl. The reference value is the printed integer.
  beta4 etc.  For larger n there are fewer powers of β than integers. The reference value is the
              coefficient of λⁿβᵐ that follows from the printed integers.
"""
import csv
import json
from fractions import Fraction
from math import factorial

with open("result.json") as f:
    result = json.load(f)
with open("tables.csv") as f:
    tables = list(csv.DictReader(f))
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

def solve(A, b):
    """Exact solution of A x = b by elimination, with at least as many equations as unknowns."""
    rows = [[*a, value] for a, value in zip(A, b)]
    size = len(A[0])
    for j in range(size):
        pivot = next(i for i in range(j, len(rows)) if rows[i][j])
        rows[j], rows[pivot] = rows[pivot], rows[j]
        rows[j] = [x/rows[j][j] for x in rows[j]]
        for i in range(len(rows)):
            if i != j:
                rows[i] = [x - rows[i][j]*y for x, y in zip(rows[i], rows[j])]
    return [row[-1] for row in rows[:size]]

# Z₀⁻ˡ in powers of β.
Z0 = [Fraction(4)] + [Fraction(3*(-1)**m, factorial(m)) for m in range(1, 12)]
inverse = [1/Z0[0]]
for m in range(1, 12):
    inverse.append(-sum(Z0[j]*inverse[m-j] for j in range(1, m+1))/Z0[0])
powers = [[Fraction(1)] + [Fraction(0)]*11]
for l in range(1, 10):
    powers.append([sum(powers[-1][j]*inverse[m-j] for j in range(m+1)) for m in range(12)])

# The printed integers as printed[observable][n][k, l].
printed = {"susceptibility": {}, "log_partition": {}}
for row in tables:
    n, k, l, integer = (int(row[name]) for name in ("n", "k", "l", "integer"))
    printed[row["observable"]].setdefault(n, {})[k, l] = integer

vandermonde = [[Fraction(lam)**n for n in range(12)] for lam in result["lambda"]]
calculated = {}
agree = total = 0
for observable, orders in printed.items():
    # For each power of β, GLC's values at the twelve λ give the powers of λ.
    # The factor 2 is for the two spins of a dimer.
    series = [solve(vandermonde, [2*Fraction(c) for c in values])
              for values in zip(*result[observable])]

    for n, c in orders.items():
        scale = Fraction((-1)**n, 12**n * factorial(n))
        if observable == "susceptibility":
            scale /= 12
        # Contribution of each c_kl to the coefficients of λⁿβᵐ, one row for each m.
        terms = [[scale*powers[l][m-k] if m >= k else Fraction(0) for k, l in c]
                 for m in range(len(series))]
        from_glc = [coefficients[n] for coefficients in series]
        from_table = [sum(t*x for t, x in zip(row, c.values())) for row in terms]
        agree += sum(x == y for x, y in zip(from_glc, from_table))
        total += len(from_glc)

        for m, value in enumerate(from_glc):
            calculated[f"{observable}_beta{m}", n] = value
        if n <= (2 if observable == "susceptibility" else 3):
            for (k, l), value in zip(c, solve(terms, from_glc)):
                calculated[f"{observable}_k{k}_l{l}", n] = value
print(agree, "of", total, "coefficients of λⁿβᵐ from the full tables agree")

for row in reference:
    value = calculated[row["observable"], int(row["power"])]
    residual = value - Fraction(row["source"])
    row.update(actual=value, residual=residual,
               status="match" if abs(residual) <= Fraction(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
