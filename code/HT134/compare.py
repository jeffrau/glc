"""Compare with McFadden and Tahir-Kheli, Phys. Rev. B 1, 3671 (1970), Eqs. (4.1), (5.1), (6.1).

The paper gives <ω⁶>_K / 2I(1)⁶ for the chain, the square and the simple cubic lattice as a
polynomial in X = S(S + 1)/3, T = I(2)/I(1) and cosines of K. Eq. (4.1) for the chain starts
    (4X)⁴ (1 - C)(951/5 - 722 C/5 + 40 C²) + ...,  C = cos K.
reference.csv has the coefficients after multiplying out. "X4,T0" with "cos2" is X⁴ T⁰ C².
"2D,X4" with "cos21" is X⁴ C_x² C_y on the square lattice, and the same for C_x C_y².
The 2 in the denominator removes the 2 of the anticommutator, Eq. (A1). What remains is
Σ_r M(r) cos(K·r).

Most coefficients disagree. Terms of order X² with T², T³ or T⁴ involve three different spins.
Each spin gives at least one factor X, so these terms must vanish. GLC has none of them.
"""
import csv
import json
from fractions import Fraction
from math import prod

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

# cos(nK) in powers of C, from cos(nK) = 2C cos((n-1)K) - cos((n-2)K).
cosine = [[1], [0, 1]]
for n in range(2, 7):
    cosine.append([2*a - b for a, b in zip([0] + cosine[-1], cosine[-2] + [0, 0])])

def polynomial(points):
    """Exact coefficients of the polynomial through points {x: y}, lowest power first."""
    total = [0]*len(points)
    for x, y in points.items():
        term = [y]
        for z in points:
            if z != x:
                term = [(a - z*b)/(x - z) for a, b in zip([0] + term, term + [0])]
        total = [a + b for a, b in zip(total, term)]
    return total

def cosine_coefficient(moments, powers):
    """Coefficient of the product of C_x, C_y, C_z to the given powers in Σ_r M(r) cos(K·r)."""
    total = 0
    for name, moment in moments.items():
        r = [int(digit) for digit in name]
        if all(n >= p for n, p in zip(r, powers)):
            # At these spins the moments are short decimals. str() reads them without rounding
            # error. r and -r along each axis give the factor 2.
            total += Fraction(str(moment)) * prod((2 if n else 1)*cosine[n][p]
                                                  for n, p in zip(r, powers))
    return total

for row in reference:
    first, second = row["model"].split(",")
    if first.endswith("D"):
        d, power_X, power_T = int(first[0]), int(second[1:]), 0
    else:
        d, power_X, power_T = 1, int(first[1:]), int(second[1:])
    powers = [int(digit) for digit in row["observable"].removeprefix("cos")]

    # First the polynomial in T at each spin, then the one in X. It runs from X² to X⁴, so
    # X² is divided out.
    at_spin = {}
    for S in [0.5, 1.5, 2]:
        X = Fraction(S*(S + 1))/3
        in_T = polynomial({T: cosine_coefficient(result[f"{d},{S},{T}"], powers)
                           for T in (range(-3, 4) if d == 1 else [0])})
        at_spin[X] = in_T[power_T]/X**2
    calculated = polynomial(at_spin)[power_X - 2]

    residual = calculated - Fraction(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
