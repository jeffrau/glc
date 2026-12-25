"""Compare with Capel, van Dongen and Siskens, Physica 76, 445 (1974) and 79A, 617 (1975).

They are Ch. I and Ch. II of van Dongen's thesis (Leiden, 1976), whose equations are cited here.

Models xyz_i_j_k are the coefficients of J1ⁱ J2ʲ J3ᵏ (β/4)ⁿ in ln z, Eqs. (3.13) and (3.14)
of Ch. II, and in χ_zz, Eq. (4.14). Models xy_i_j_k are those of S₋₁ⁱ S₁ʲ Bᵏ βⁿ in χ_xx,
Eq. (5.18) of Ch. I, with S₋₁ = J1/2 and S₁ = J2/2. Here n is the power in reference.csv.
At order βⁿ the couplings and B have total degree n in ln z and n - 1 in χ.
"""
import csv
import json
from fractions import Fraction

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

def polynomial(samples, degree):
    """Coefficients {(i, j): c} of xⁱ yʲ, from the values at all integers with x + y ≤ degree."""
    powers = [(i, j) for i in range(degree + 1) for j in range(degree + 1 - i)]
    equations = [[Fraction(x)**i * y**j for i, j in powers] + [samples[x, y]] for x, y in powers]
    for k in range(len(powers)):  # exact elimination
        pivot = next(i for i in range(k, len(powers)) if equations[i][k])
        equations[k], equations[pivot] = equations[pivot], equations[k]
        equations[k] = [c/equations[k][k] for c in equations[k]]
        for i, e in enumerate(equations):
            if i != k and e[k]:
                equations[i] = [a - e[k]*b for a, b in zip(e, equations[k])]
    return {p: e[-1] for p, e in zip(powers, equations)}

coefficient = {}  # coefficient[observable, n][i, j, k]
for observable, n in {(row["observable"], int(row["power"])) for row in reference}:
    degree = n if observable == "log_partition" else n - 1
    scale = 1 if observable == "transverse" else 4**n  # β or β/4
    samples = {}
    for point, series in result[observable].items():
        x, y = map(int, point.split(","))
        samples[x, y] = scale*Fraction(series[n])
    coefficient[observable, n] = {(i, j, degree - i - j): c
                                  for (i, j), c in polynomial(samples, degree).items()}

for row in reference:
    i, j, k = map(int, row["model"].split("_")[1:])
    calculated = coefficient[row["observable"], int(row["power"])][i, j, k]
    residual = calculated - Fraction(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if residual == 0 else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
nonzero = sum(c != 0 for terms in coefficient.values() for c in terms.values())
print(nonzero - len(reference), "nonzero coefficients that the paper does not have")
