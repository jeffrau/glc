"""Compare with Placke and Breuckmann, Phys. Rev. E 107, 024125 (2023), Eq. (30).

The equation lists 1/χ in powers of w = v², v = tanh β, and α, where 1 - 2p = αv and, leaving out
the factor β of Eq. (28),
    χ = (1/N) Σ_ij [<σ_i σ_j>].
[...] is the average over the bond signs. In reference.csv "disorder3" is the coefficient of α³.
"nishimori" is the Edwards-Anderson susceptibility χ_EA = (1/N) Σ_ij [<σ_i σ_j>²] at α = 1. There
[<σ_i σ_j>²] = [<σ_i σ_j>], so the published values are those of Eq. (30) at α = 1. The paper's
Eq. (25) has 1/N² in χ_EA. The 1/N used here is that of Eq. (28), on which the series is based.

From clusters to the lattice. Let A_ij be the averaged quantity in χ. If two parts of a cluster
share only site c, then A_ij = A_ic A_cj for i and j in different parts. The sum of all elements of
A⁻¹, less one per site, is then the sum over the two parts. So 1/χ - 1 on the lattice is a sum over
clusters that cannot be cut at a single site. Each of their bonds gives at least one factor w. The
smallest are a bond and a pentagon. The next is two pentagons sharing a bond, with a ring of eight.
"""
import csv
import json
from fractions import Fraction
from itertools import product
import numpy as np

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

# A series in v and α is an array a[n, m] with the coefficients of vⁿ αᵐ, through v¹⁰ = w⁵.
# α only appears as αv, so m is at most n.
one = np.zeros((11, 21), dtype=int)
one[0, 0] = 1

def multiply(a, b):
    """Product of two series. The rows can be joined because their second halves are zero."""
    return np.convolve(a.ravel(), b.ravel())[:11*21].reshape(11, 21)

def reciprocal(a):
    """1/a for a series that starts with 1."""
    out = one
    for _ in range(10):  # Each round gives one more power of v.
        out = one - multiply(a - one, out)
    return out

def in_v(series):
    """Substitute β = v + v³/3 + v⁵/5 + ... The coefficients of vⁿ are integers."""
    out = [Fraction(0)]*11
    for c in reversed(series):
        out = [Fraction(c)] + [sum(out[n-k]/k for k in range(1, n+1, 2)) for n in range(1, 11)]
    series = 0*one
    series[:, 0] = [int(c) for c in out]
    return series

v, alpha_v = 0*one, 0*one
v[1, 0] = alpha_v[1, 1] = 1
correlation = {name: {(i, j): in_v(c) for i, j, c in pairs} for name, pairs in result.items()}

inverse_chi = {}
for name, k in [("inverse", 1), ("ea", 2)]:  # χ and χ_EA
    def power(c):
        return c if k == 1 else multiply(c, c)

    # One bond. A ferromagnetic bond has probability (1 + αv)/2 and correlation v, an
    # antiferromagnetic one has (1 - αv)/2 and -v. The matrix A is [[1, a], [a, 1]].
    a = (multiply(one + alpha_v, power(v)) + multiply(one - alpha_v, power(-v)))//2
    bond = 2*reciprocal(one + a) - 2*one

    # Pentagon. Bond i joins the sites i and i+1. F = 1 is ferromagnetic, F = -1 antiferromagnetic.
    row = 32*one  # 2⁵ times the sum of a row of A. It is the same for every site.
    for F in product([1, -1], repeat=5):
        weight = one  # 2⁵ times the probability
        for sign in F:
            weight = multiply(weight, one + sign*alpha_v)
        pairs = correlation["ferromagnetic" if np.prod(F) == 1 else "one antiferromagnetic"]
        for j in range(1, 5):
            # Turning spins maps this choice of signs onto one of the two that GLC calculated.
            c = np.prod(F[:j])*pairs[0, j]
            row = row + multiply(weight, power(c))
    pentagon = 5*reciprocal(row//32) - 5*one - 5*bond

    # Each site has five halves of a bond and five fifths of a pentagon.
    inverse_chi[name] = one + 5*bond//2 + pentagon

for row in reference:
    n = 2*int(row["power"])  # w = v²
    if row["model"] == "nishimori":
        calculated = inverse_chi["ea"][n].sum()  # α = 1
    else:
        calculated = inverse_chi["inverse"][n, int(row["model"].removeprefix("disorder"))]
    residual = calculated - int(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= int(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
