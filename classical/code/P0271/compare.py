"""Compare with Fisch and Harris, Phys. Rev. Lett. 38, 785 (1977), Table I.

The table lists a_nm in χ_Q = 1 + Σ_nm a_nm dⁿ wᵐ, w = tanh²(J/kT). Here "ea3" is the row n = 3, the
coefficients of d³, and the power is m.

On an open cluster let A_ij = [<S_i S_j>²], averaged over the signs of the bonds. If the cluster falls into
two parts when site c is removed, then A_ij = A_ic A_cj for i and j in different parts. The sum of all
elements of A⁻¹, less one per site, is then the sum over the two parts. So 1/χ_Q - 1 on the lattice is a
sum over clusters that cannot be cut at a single site. Each of their bonds gives at least one power of w,
and each direction they extend in needs at least two bonds. (A single bond is the exception.) Hence
  - those with up to seven bonds fit in a bond, a square, two squares sharing an edge or a cube,
  - the coefficient of wᵏ in 1/χ_Q has no power of d above dᵏᐟ² (for k > 1). Leaving out k = 8, 9 and 10
    changes χ_Q at order wᵐ only for powers of d up to d^(m-4).
The four highest powers of d at each order in Table I are therefore complete. These are compared. The lower
powers in w⁵ to w⁷ are complete too, but they are not in reference.csv.
"""
import csv
import json
from fractions import Fraction
import numpy as np

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

def in_v(series):
    """Substitute K = v + v³/3 + v⁵/5 + ... in a series in K = J/kT."""
    out = [Fraction(0)]*len(series)
    for c in reversed(series):  # out becomes c + K·out
        out = [Fraction(c)] + [sum(out[n-k]/k for k in range(1, n+1, 2)) for n in range(1, len(series))]
    return out

size = {"bond": (2, 1), "square": (4, 4), "two squares": (6, 7), "cube": (8, 12)}  # sites, bonds
total = {}
for name, (N, bonds) in size.items():
    A = np.zeros((8, N, N), dtype=object)  # The first index is the power of w = v².
    A[0] = np.eye(N, dtype=int)
    for run in result[name]:
        # Z = 2^N cosh^bonds(K) z, where z is a polynomial in v: 1 plus a term ±v^l for each closed
        # graph of l bonds. The numerator of <S_i S_j> = n_ij/z is one too. On the cube the
        # degrees are at most 8 and 9, so the series through K⁹ gives both in full.
        log_z = [N*c for c in in_v(run["log Z"])]
        for n in range(2, 10, 2):
            log_z[n] -= Fraction(bonds, n)  # ln cosh K = v²/2 + v⁴/4 + ...
        z = [Fraction(1)]
        for n in range(1, 10):
            z.append(sum(k*log_z[k]*z[n-k] for k in range(1, n+1))/n)
        one_over_z = [Fraction(1)]
        for n in range(1, 15):
            one_over_z.append(-sum(z[k]*one_over_z[n-k] for k in range(1, min(n, 9) + 1)))

        for i, j, correlation in run["correlations"]:
            numerator = np.convolve(z, in_v(correlation))[:10]
            correlation = np.convolve(numerator, one_over_z)[:15]
            square = np.convolve(correlation, correlation)[:15:2]  # powers of w through w⁷
            A[:, i, j] += square/len(result[name])  # All choices of the signs are equally likely.
            A[:, j, i] = A[:, i, j]

    # Solve Σ_j A_ij u_j = 1 power by power. Then Σ_i u_i is the sum of all elements of A⁻¹.
    u = [np.ones(N, dtype=int)]
    for n in range(1, 8):
        u.append(-sum(A[k] @ u[n-k] for k in range(1, n+1)))
    total[name] = np.array([0] + [u[n].sum() for n in range(1, 8)])

# Subtract from each cluster the smaller ones it contains.
bond = total["bond"]
square = total["square"] - 4*bond
two_squares = total["two squares"] - 7*bond - 2*square
cube = total["cube"] - 12*bond - 6*square

# Each site has d bonds, d(d-1)/2 squares, twice as many pairs of squares in a plane, and
# d(d-1)(d-2)/6 cubes. The columns are the powers of d.
F = Fraction
inverse = (np.outer(bond, [0, 1, 0, 0]) + np.outer(square + 2*two_squares, [0, -F(1, 2), F(1, 2), 0])
           + np.outer(cube, [0, F(1, 3), -F(1, 2), F(1, 6)]))  # 1/χ_Q - 1

chi = np.zeros((11, 11), dtype=object)  # chi[m, n] multiplies wᵐ dⁿ.
chi[0, 0] = 1
for m in range(1, 11):
    for k in range(1, min(m, 7) + 1):
        chi[m] -= np.convolve(inverse[k], chi[m-k])[:11]

for row in reference:
    calculated = chi[int(row["power"]), int(row["observable"].removeprefix("ea"))]
    residual = calculated - Fraction(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= Fraction(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
