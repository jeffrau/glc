"""Compare with Singh and Young, Phys. Rev. E 96, 012127 (2017), Eq. (5) and the supplement.

The supplement lists a_nm in
    χ_SG = (1/N) Σ_ij [(<S_i S_j> - <S_i><S_j>)²] = Σ_nm a_nm wⁿ uᵐ,  w = tanh²(J/T), u = tanh²(h/T),
for d = 1 to 10, where [...] is the average over the bond signs. In reference.csv "glass3" is d = 3,
"u2" is m = 2 and power is n.

The series is a sum over connected clusters of bonds on the lattice. A cluster of n bonds starts at
wⁿ, because each bond has to occur twice after the average.
"""
import csv
import json
from fractions import Fraction
from itertools import combinations, product
from math import comb
import numpy as np

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

# A series in v = tanh(J/T) and t = tanh(h/T) is an array a[n, m] with the coefficients of vⁿ tᵐ,
# through v⁸ = w⁴. The powers of t stay below 40.
one = np.zeros((9, 40), dtype=int)
one[0, 0] = 1

def multiply(a, b):
    """Product of two series. The rows can be joined because their ends are zero."""
    return np.convolve(a.ravel(), b.ravel())[:9*40].reshape(9, 40)

def reciprocal(a):
    """1/a for a series that starts with 1."""
    out = one
    for _ in range(8):  # Each round gives one more power of v.
        out = one - multiply(a - one, out)
    return out

def in_v(series):
    """Substitute K = v + v³/3 + v⁵/5 + ... The coefficients of vⁿ are integers."""
    out = [Fraction(0)]*9
    for c in reversed(series):
        out = [Fraction(c)] + [sum(out[n-k]/k for k in range(1, n+1, 2)) for n in range(1, 9)]
    series = 0*one
    series[:, 0] = [int(c) for c in out]
    return series

def susceptibility(cluster):
    """Σ_ij [(<S_i S_j> - <S_i><S_j>)²] of an open cluster."""
    bonds = [tuple(bond) for bond in cluster["bonds"]]
    N = max(max(bond) for bond in bonds) + 1
    total, count = 0*one, 0
    for pairs in cluster["correlations"].values():
        # Zero-field averages <Π S_i> over sets of two and four sites.
        average = {frozenset(): one}
        for i, j, c in pairs:
            average[frozenset([i, j])] = in_v(c)
        for four in combinations(range(N), 4):
            if len(bonds) == N:
                # Square: the bonds 01 and 23, or 12 and 30, connect all four sites. These two
                # terms are the same as the two paths between opposite corners.
                average[frozenset(four)] = average[frozenset([0, 2])]
            else:
                # Tree: the product over the bonds that have an odd number of the sites on each side.
                left, value = set(four), one
                for i, j in reversed(bonds):  # j is farther from site 0 than i.
                    if j in left:
                        value = multiply(value, average[frozenset([i, j])])
                        left ^= {i, j}
                average[frozenset(four)] = value

        # Other choices of the bond signs differ by S_i -> s_i S_i.
        for s in product([1, -1], repeat=N):
            def in_field(sites):
                """<Π_sites S_i Π_all (1 + t S_i)> at zero field. S_i² = 1."""
                out = 0*one
                for others, value in average.items():
                    m = len(others ^ sites)  # number of factors t S_i
                    out[:, m:] += np.prod([s[i] for i in others], dtype=int)*value[:, :40-m]
                return out

            # exp(h S_i/T) is proportional to 1 + t S_i.
            one_over_z = reciprocal(in_field(frozenset()))
            M = [multiply(in_field(frozenset([i])), one_over_z) for i in range(N)]
            for i in range(N):
                for j in range(i, N):
                    SS = one if i == j else multiply(in_field(frozenset([i, j])), one_over_z)
                    c = SS - multiply(M[i], M[j])
                    total += (1 if i == j else 2)*multiply(c, c)
            count += 1
    return total//count

site = 0*one
site[0, [0, 2, 4]] = 1, -2, 1  # (1 - t²)² for a single spin

# Subtract from each cluster the sites and smaller clusters it contains.
weight = {}
for name, cluster in result.items():
    bonds = cluster["bonds"]
    N = max(max(bond) for bond in bonds) + 1
    weight[name] = susceptibility(cluster) - N*site
    for size in range(1, len(bonds)):
        for part in combinations(bonds, size):
            sites = [i for bond in part for i in bond]
            if len(set(sites)) == size + 1:  # connected
                if size == 1:
                    smaller = "bond"
                elif max(sites.count(i) for i in sites) == 3:
                    smaller = "star of 3"
                else:
                    smaller = f"path of {size}"
                weight[name] = weight[name] - weight[smaller]

chi = {}
for d in range(1, 11):
    z = 2*d  # neighbours
    squares = comb(d, 2)
    # Number of each cluster per site. Paths are walks that never turn back, counted from both ends.
    # Of the walks with four steps, eight for each square return to the start.
    number = {"bond": d,
              "path of 2": z*(z-1)//2,
              "path of 3": z*(z-1)**2//2,
              "star of 3": comb(z, 3),
              "path of 4": z*(z-1)**3//2 - 4*squares,
              "branched": 3*comb(z, 3)*(z-1),
              "star of 4": comb(z, 4),
              "square": squares}
    chi[d] = site + sum(number[name]*weight[name] for name in weight)

for row in reference:
    d, m, n = int(row["model"].removeprefix("glass")), int(row["observable"][1:]), int(row["power"])
    calculated = chi[d][2*n, 2*m]
    residual = calculated - int(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= int(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
