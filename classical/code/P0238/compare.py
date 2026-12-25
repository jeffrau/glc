"""Compare with Campostrini et al., arXiv:cond-mat/0701069 (2007), and the coefficients released with it.

The paper defines m₂ₖ = Σ_x |x|²ᵏ <φ(0)φ(x)> and the connected 2j-point functions summed over the
lattice, χ₂ⱼ, Eqs. (6) to (8). The coefficient of βⁿ in each is a polynomial, Eq. (9), in
    c_k = <φ²ᵏ>/(2ᵏ k!) at β = 0, Eq. (10).
The released file series.TXT (EPAPS E-PRBMDO-74-051634) lists the polynomials. In reference.csv "moment211" is
the factor of c₂c₁c₁, and terms that are not in the file are zero.

Each bond puts one φ on each of its two sites and the fields add 2j, or two for m₂ₖ. A term is
therefore a product c_k c_l ... with k + l + ... = n + j (n + 1 for m₂ₖ). A site meets a bond at most n
times, so no index exceeds n/2 + j.

The polynomials are found in full to the orders listed in reference.csv. Higher orders are tested by their
value for two weights, computed in reference.csv from the released polynomials:
    "xyunit"  the XY model with |φ| = 1, c_k = 1/(2ᵏ k!), Eq. (13),
    "sphere"  φ = (Sˣ, Sʸ) of a spin S uniform on the unit sphere, c_k = 1/(1·3·5···(2k+1)).

Normalization. All quantities are for one component of φ. This is inferred from the released terms at n = 0,
where χ₂ = c₁ = <φ²>/2.

The XY values of m₈ disagree from β⁶ on. There the released m₈ contradicts the released m₄ and m₆: in a term
with at most four factors and even n, φ(0) and φ(x) are at most two steps apart, so x² is 0, 2 or 4 and
m₈ = 6m₆ - 8m₄. This fails from β⁶ on, while m₆ = 6m₄ - 8m₂ always holds.
"""
import csv
import json
from fractions import Fraction
from functools import cache
from itertools import combinations_with_replacement, permutations
from math import comb, factorial, prod

with open("result.json") as f:
    result = json.load(f)
runs = {(run["a"], run["v"], run["t"]): run["chi"] for run in result["spheres"]}
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

def solve(matrix, values):
    """Exact solution of linear equations. There can be more equations than unknowns, and all must hold."""
    rows = [[Fraction(x) for x in row] + [Fraction(y)] for row, y in zip(matrix, values)]
    unknowns = len(matrix[0])
    for k in range(unknowns):
        pivot = next(i for i in range(k, len(rows)) if rows[i][k])
        rows[k], rows[pivot] = rows[pivot], rows[k]
        rows[k] = [x/rows[k][k] for x in rows[k]]
        for i, row in enumerate(rows):
            if i != k and row[k]:
                rows[i] = [x - row[k]*y for x, y in zip(row, rows[k])]
    assert not any(row[-1] for row in rows[unknowns:])
    return [row[-1] for row in rows[:unknowns]]

@cache
def split(a, v, j, N):
    """Separate the bonds from the potential. The coefficient of βᴺ is Σ_r tʳ A(N - r, r), where A(n, r)
    has n bonds and r factors of z²ᵃ. Returns A(N - r, r) for r = 0 to N."""
    ts = range(N + 1)
    return solve([[t**r for r in range(N + 1)] for t in ts], [runs[a, v, t][str(2*j)][N] for t in ts])

# Moments of φ = (Sˣ, Sʸ) for a spin on the unit sphere with weight exp(s z²ᵃ), s = βt, as power series
# in s through s¹⁵. Here φ² = 1 - z² and z is uniform between -1 and 1, so
#     <φ²ᵏ z²ᵐ> = ∫₀¹ (1 - z²)ᵏ z²ᵐ dz = Σ_i (-1)ⁱ C(k, i)/(2m + 2i + 1).
def multiply(f, g):
    return [sum(f[i]*g[r-i] for i in range(r + 1)) for r in range(len(f))]

@cache
def sphere_moment(a, k):
    """The series c_k(s)."""
    def integral(k):
        return [sum(Fraction((-1)**i * comb(k, i), 2*a*r + 2*i + 1) for i in range(k + 1))/factorial(r)
                for r in range(16)]
    numerator, norm = integral(k), integral(0)
    c = []
    for r in range(16):
        c.append(numerator[r] - sum(c[r-i]*norm[i] for i in range(1, r + 1)))
    return [x/(2**k * factorial(k)) for x in c]

def partitions(total, largest):
    """All ways to write total as a sum of integers up to largest, in decreasing order."""
    if total == 0:
        return [()]
    return [(k, *rest) for k in range(1, min(total, largest) + 1) for rest in partitions(total - k, k)]

@cache
def spatial_moments(a, n, r):
    """The terms of order βⁿ sʳ in m₂, m₄, m₆ and m₈, for n ≤ 5, from the response at six wavevectors
    along x, Σ_x C(x) cos(q x₁)."""
    # Unknowns: C(x) for each class of sites (i, j, k) that cubic symmetry relates. At order n the distance
    # i + j + k is n, n-2, ... . At distance n only the shortest paths contribute. Their number is
    # n!/(i! j! k!) and all have the same weight, so these classes share one unknown.
    unknowns = {}
    for x in combinations_with_replacement(range(n + 1), 3):
        if sum(x) <= n and (n - sum(x)) % 2 == 0:
            sites = len(set(permutations(x))) * 2**sum(i > 0 for i in x)
            if sum(x) == n:
                unknowns.setdefault("shortest", []).append((x, sites*factorial(n)//prod(map(factorial, x))))
            else:
                unknowns[x] = [(x, sites)]
    matrix, values = [], []
    for v in range(6):
        cosine = [1, Fraction(1 - v*v, 1 + v*v)]  # cos(q i) for i = 0, 1, 2, ...
        while len(cosine) <= n:
            cosine.append(2*cosine[1]*cosine[-1] - cosine[-2])
        # The three axes are equivalent, so cos(q x₁) is averaged over i, j and k.
        matrix.append([sum(weight*sum(cosine[i] for i in x) for x, weight in classes)/Fraction(3)
                       for classes in unknowns.values()])
        values.append(split(a, v, 1, n + r)[r])
    C = solve(matrix, values)
    return {f"m{2*k}": sum(c*weight*sum(i*i for i in x)**k
                           for c, classes in zip(C, unknowns.values()) for x, weight in classes)
            for k in (1, 2, 3, 4)}

@cache
def polynomial(quantity, n):
    """Coefficient of βⁿ as {(k, l, ...): factor of c_k c_l ...}."""
    chi = quantity.startswith("chi")
    j = int(quantity[3:])//2 if chi else 1
    last = 17 - 2*j if chi else 8  # last power of β in result.json
    terms = partitions(n + j, n//2 + j)
    matrix, values = [], []
    for a in range(1, 6):
        products = []
        for term in terms:
            series = [1] + [0]*15
            for k in term:
                series = multiply(series, sphere_moment(a, k))
            products.append(series)
        for r in range(last - n + 1):
            matrix.append([series[r] for series in products])
            values.append(split(a, 0, j, n + r)[r] if chi else spatial_moments(a, n, r)[quantity])
    return dict(zip(terms, solve(matrix, values)))

for row in reference:
    quantity, n = row["observable"], int(row["power"])
    if row["model"] == "sphere":
        calculated = Fraction(runs[1, 0, 0][quantity[3:]][n])  # t = 0
    elif row["model"] == "xyunit" and quantity.startswith("chi"):
        calculated = Fraction(result["xy"]["chi"][quantity[3:]][n])
    elif row["model"] == "xyunit":
        calculated = Fraction(sum((x*x + y*y + z*z)**(int(quantity[1:])//2) * correlation[n]
                                  for (x, y, z), correlation in result["xy"]["correlations"]))
    else:
        term = tuple(int(k) for k in row["model"].removeprefix("moment"))
        calculated = polynomial(quantity, n)[term]
    residual = calculated - Fraction(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= Fraction(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
