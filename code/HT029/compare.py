"""Compare with Bernu and Lhuillier, Phys. Rev. Lett. 114, 057201 (2015), Supplement, Sec. III.

The paper writes, per spin, Eqs. (12) and (13),
    ln Z = L_0 + L_2 (βh)²/(2² 2!) + L_4 (βh)⁴/(2⁴ 4!) + ...,   L_m = Σ_n L_{m,n} βⁿ/n!.
The mth derivative of ln Z with respect to h at h = 0 is therefore βᵐ L_m/2ᵐ, and
    L_{m,n} = 2ᵐ n! × (its coefficient of βⁿ⁺ᵐ).
L_{m,n} is a homogeneous polynomial of degree n in J1, J2 and Jd. "L2_J2_1_Jd_3" with power n
is the coefficient of J1ⁿ⁻⁴ J2 Jd³ in L_{2,n}.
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
def polynomial(m, n, present):
    """Coefficients in L_{m,n} of the terms J1ᵃ J2ᵇ Jdᶜ made of the exchanges present."""
    terms = [(n-b-c, b, c) for b in range(n+1) for c in range(n+1-b)]
    terms = [t for t in terms if not any(power and not p for power, p in zip(t, present))]
    # One linear equation for each run that has only these exchanges and reaches βⁿ⁺ᵐ.
    equations = []
    for run in result:
        if run["order"] >= n+m and not any(J and not p for J, p in zip(run["J"], present)):
            J1, J2, Jd = run["J"]
            value = 2**m * factorial(n) * Fraction(run[str(m)][n+m])
            equations.append([Fraction(J1**a * J2**b * Jd**c) for a, b, c in terms] + [value])
    # Exact elimination.
    for k in range(len(terms)):
        pivot = next(i for i in range(k, len(equations)) if equations[i][k])
        equations[k], equations[pivot] = equations[pivot], equations[k]
        equations[k] = [x/equations[k][k] for x in equations[k]]
        for i, e in enumerate(equations):
            if i != k and e[k]:
                equations[i] = [x - e[k]*y for x, y in zip(e, equations[k])]
    return {t: equations[k][-1] for k, t in enumerate(terms)}

for row in reference:
    n = int(row["power"])
    L, _, b, _, c = row["observable"].split("_")
    a, b, c = n-int(b)-int(c), int(b), int(c)
    present = (a > 0, b > 0, c > 0)
    calculated = polynomial(int(L[1:]), n, present)[a, b, c]
    residual = calculated - Fraction(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if residual == 0 else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
