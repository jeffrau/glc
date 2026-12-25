"""Compare with Singh and Adler, Phys. Rev. B 54, 364 (1996), Tables I and II.

The tables list series in w = v², v = tanh(J/kT), on the Nishimori line 2p - 1 = v, for
    χ_mn = (1/N) Σ_ij [<S_i S_j>^m]^n   with (m, n) = (2, 1) and (2, 2), Eq. (4),
    χ_v = v ∂χ_21/∂v.
[...] is the average over the bond signs. The derivative is taken at fixed p, before setting 2p - 1 = v.

From clusters to the lattice. Let A_ij be the averaged quantity in χ. If two parts of a cluster
share only site c, then A_ij = A_ic A_cj for i and j in different parts. The sum of all elements of
A⁻¹, less one per site, is then the sum over the two parts. So 1/χ - 1 on the lattice is a sum over
clusters that cannot be cut at a single site. Each of their bonds gives at least one power of w.
Those with up to seven bonds fit in a bond, a square, two squares sharing an edge or a cube.
"""
import csv
import json
from fractions import Fraction
from math import comb
import numpy as np

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

def in_v(series):
    """Substitute K = v + v³/3 + v⁵/5 + ... in a series in K = J/kT."""
    out = [Fraction(0)]*len(series)
    for c in reversed(series):
        out = [Fraction(c)] + [sum(out[n-k]/k for k in range(1, n+1, 2)) for n in range(1, len(series))]
    return out

def multiply(a, b):
    """Product of two series in v, through v¹⁴ = w⁷."""
    return np.convolve(a, b)[:15]

def reciprocal(a):
    """1/a for a series that starts with 1."""
    out = [Fraction(1)]
    for n in range(1, len(a)):
        out.append(-sum(a[k]*out[n-k] for k in range(1, n+1)))
    return np.array(out)

def solve(A):
    """The vector u with A u = (1, 1, ..., 1), in powers of w. A is the unit matrix at w = 0."""
    u = [np.ones(A.shape[1], dtype=int)]
    for n in range(1, 8):
        u.append(-sum(A[k] @ u[n-k] for k in range(1, n+1)))
    return u

size = {"bond": (2, 1), "square": (4, 4), "two squares": (6, 7), "cube": (8, 12)}  # sites, bonds
total = {}
for name, (N, bonds) in size.items():
    A = np.zeros((8, N, N), dtype=object)   # [<S_i S_j>²], the first index is the power of w
    dA = np.zeros((8, N, N), dtype=object)  # [v ∂<S_i S_j>²/∂v]
    A[0] = np.eye(N, dtype=int)
    for run in result[name]:
        # Z = 2^N cosh^bonds(K) z, where z is a polynomial in v: 1 plus a term ±v^l for each closed
        # graph of l bonds. The numerator of <S_i S_j> = n_ij/z is one too. On the cube the
        # degrees are at most 8 and 9, so the series through K⁹ gives both in full.
        log_z = [N*c for c in in_v(run["log Z"])]
        for n in range(2, 10, 2):
            log_z[n] -= Fraction(bonds, n)  # log cosh K = v²/2 + v⁴/4 + ...
        z = [Fraction(1)]
        for n in range(1, 10):
            z.append(sum(k*log_z[k]*z[n-k] for k in range(1, n+1))/n)
        one_over_z = reciprocal(z + [0]*5)

        for i, j, correlation in run["correlations"]:
            numerator = np.convolve(z, in_v(correlation))[:10]
            correlation = multiply(numerator, one_over_z)
            square = multiply(correlation, correlation)
            slope = np.arange(15)*square  # v ∂/∂v
            # On the Nishimori line this choice of signs has probability z/(number of choices).
            A[:, i, j] += multiply(z, square)[::2]/len(result[name])
            dA[:, i, j] += multiply(z, slope)[::2]/len(result[name])
            A[:, j, i], dA[:, j, i] = A[:, i, j], dA[:, i, j]

    A_squared = np.array([sum(A[k]*A[n-k] for k in range(n+1)) for n in range(8)])  # each element squared
    u, u_pair = solve(A), solve(A_squared)
    # Sums of all elements of A⁻¹ and of its derivative -A⁻¹ dA A⁻¹.
    total[name, "ea"] = np.array([0] + [u[n].sum() for n in range(1, 8)])
    total[name, "pair"] = np.array([0] + [u_pair[n].sum() for n in range(1, 8)])
    total[name, "slope"] = np.array([-sum(u[k] @ dA[l] @ u[n-k-l] for k in range(n+1) for l in range(n-k+1))
                                     for n in range(8)])

def lattice(quantity, d):
    """Sum over the clusters on the d-dimensional lattice, per site."""
    # Subtract from each cluster the smaller ones it contains.
    bond = total["bond", quantity]
    square = total["square", quantity] - 4*bond
    two_squares = total["two squares", quantity] - 7*bond - 2*square
    cube = total["cube", quantity] - 12*bond - 6*square
    # Each plane has one square and two pairs of squares in a line per site. Bent pairs are in the cube.
    return d*bond + comb(d, 2)*(square + 2*two_squares) + comb(d, 3)*cube

one = np.eye(8, dtype=int)[0]
series = {}
for d in (2, 4):
    chi = reciprocal(one + lattice("ea", d))
    series[f"line{d}", "ea"] = chi  # χ_21
    series[f"line{d}", "pair"] = reciprocal(one + lattice("pair", d))  # χ_22
    # χ_v = -χ² v ∂(1/χ)/∂v
    series[f"line{d}", "slope"] = -np.convolve(np.convolve(chi, chi), lattice("slope", d))

for row in reference:
    calculated = series[row["model"], row["observable"]][int(row["power"])]
    residual = calculated - Fraction(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= Fraction(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
