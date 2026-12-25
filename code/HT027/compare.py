"""Compare with Bernu et al., Phys. Rev. B 87, 155107 (2013), Supplement, Eqs. (D4)-(D43).

With ν2 = J2/J1 and ν3 = Jd/J1 the paper prints polynomials p_n and q_n, defined by
    χ T/(1/4) = Σ_n p_n(ν2, ν3)/n! (βJ1/2)ⁿ,   C = Σ_n q_n(ν2, ν3)/n! (βJ1/2)ⁿ,
where 1/4 is the Curie constant per spin. So p_n is 4·2ⁿ n! times the coefficient of βⁿ⁺¹ in χ,
and q_n is 2ⁿ n! times the coefficient of βⁿ in C.

reference.csv lists the coefficients of ν2ᵃ ν3ᵇ within the orders calculated here. The paper prints
208 more. A term missing from a printed polynomial counts as zero.

Two printed constant terms are wrong. Eqs. (D39) and (D40) print 559095695/2 for q_10(0, 0). It
must equal the coefficient of ν2¹⁰ in Eq. (D39), 1559095695/2, because J2 alone gives separate
kagome lattices. Eq. (D41) prints q_11(0, 0) with the wrong sign.
"""
import csv
import json
from fractions import Fraction
from functools import cache
from math import factorial

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

@cache
def polynomial(series, n, model):
    """Coefficients of p_n or q_n for each pair of powers (a, b), from as many runs."""
    powers = {"M12d": [(a, k-a) for k in range(n+1) for a in range(k+1)],  # J1, J2 and Jd
              "M120": [(a, 0) for a in range(n+1)],                        # J1 and J2
              "M10d": [(0, b) for b in range(n+1)],                        # J1 and Jd
              "M100": [(0, 0)]}[model]                                     # J1 only
    equations = []
    for run in result[model][:len(powers)]:
        nu2, nu3 = run["nu"]
        value = 4*Fraction(run["chi"][n+1]) if series == "p" else Fraction(run["C"][n])
        equations.append([Fraction(nu2**a * nu3**b) for a, b in powers] + [2**n*factorial(n)*value])
    # Exact elimination.
    for k in range(len(powers)):
        pivot = next(i for i in range(k, len(powers)) if equations[i][k])
        equations[k], equations[pivot] = equations[pivot], equations[k]
        equations[k] = [x/equations[k][k] for x in equations[k]]
        for i, e in enumerate(equations):
            if i != k and e[k]:
                equations[i] = [x - e[k]*y for x, y in zip(e, equations[k])]
    return {power: e[-1] for power, e in zip(powers, equations)}

for row in reference:
    series, n = row["observable"][0], int(row["power"])  # p or q
    a, b = int(row["a"]), int(row["b"])
    # Above this order only the models with fewer exchanges are available.
    if n <= {"p": 6, "q": 8}[series]:
        model = "M12d"
    elif a:
        model = "M120"
    elif b:
        model = "M10d"
    else:
        model = "M100"
    calculated = polynomial(series, n, model)[a, b]

    residual = calculated - Fraction(row["source"])
    row.update(actual=calculated, residual=residual, status="match" if residual == 0 else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
