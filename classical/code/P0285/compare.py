"""Compare with Fisch, Phys. Rev. B 44, 652 (1991), Tables I-VI.

With w = tanh(J/T), x = 2p - 1 and [...] the average over the bond signs, the tables list
    chi{m}      c_mn in  T χ   = Σ_j [<S_i S_j>]  = 1 + Σ c_mn xᵐ wⁿ,  Eq. (3)
    overlap{m}  d_mn in  T χ_Q = Σ_j [<S_i S_j>²] = 1 + Σ d_mn xᵐ wⁿ,  Eq. (5)
The column "power" is n. Coefficients the tables leave out are zero.

Eq. (4) writes the sum in χ_Q over pairs i < j, which is half of the sum over j ≠ i. The tables hold
the full sum: d_02 is the number of neighbours, and χ_Q = χ at x = w, as Sec. IV requires.

From clusters to the lattice. Let M_ij be [<S_i S_j>] or [<S_i S_j>²]. If two parts of a cluster share
only site c, then M_ij = M_ic M_cj for i and j in different parts. The sum of all elements of M⁻¹, less
one per site, is then the sum over the two parts. So 1/(Tχ) - 1 on the lattice is a sum over clusters
that cannot be cut at a single site. Each of their bonds gives at least one power of w. Those with
up to seven bonds fit in a bond, a square, two squares sharing an edge or a cube, so these give the
series through w⁷. For χ_Q at x = 0 each bond gives at least w², and they give it through w¹⁴.
"""
import csv
import json
from fractions import Fraction
from itertools import product
from math import comb
import numpy as np

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

def in_w(series):
    """Substitute K = w + w³/3 + w⁵/5 + ... in a series in K = J/T."""
    out = [Fraction(0)]*len(series)
    for c in reversed(series):
        out = [Fraction(c)] + [sum(out[n-k]/k for k in range(1, n+1, 2)) for n in range(1, len(series))]
    return out

# In all arrays the first index is the power of w, 0 to 14, and the second the power of x, 0 to 7.
# Beyond w⁷ only the x⁰ terms of χ_Q are complete on the lattice.
total = {}
for name, runs in result.items():
    bonds = len(runs[0]["bonds"])
    N = 1 + max(j for _, j, _ in runs[0]["bonds"])
    # Probability of a set of signs with k negative bonds, times 2^bonds: (1 + x)^(bonds-k) (1 - x)^k.
    probability = []
    for k in range(bonds + 1):
        polynomial = np.array([1])
        for sign in [1]*(bonds - k) + [-1]*k:
            polynomial = np.convolve(polynomial, [1, sign])
        probability.append(np.append(polynomial, [0]*8)[:8])

    M = {"chi": np.zeros((15, 8, N, N), dtype=object), "overlap": np.zeros((15, 8, N, N), dtype=object)}
    M["chi"][0, 0] = M["overlap"][0, 0] = np.eye(N, dtype=int)
    for run in runs:
        # Turning spins (g_i = ±1) gives every other set of signs with the same product around each
        # loop. It multiplies bond ij and <S_i S_j> by g_i g_j. The square does not change.
        weight = {"chi": np.zeros((8, N, N), dtype=int), "overlap": np.zeros((8, N, N), dtype=int)}
        for g in product([1, -1], repeat=N-1):
            g = np.array([1, *g])
            negative = sum(sign*g[i]*g[j] == -1 for i, j, sign in run["bonds"])
            weight["chi"] += np.multiply.outer(probability[negative], np.outer(g, g))
            weight["overlap"] += probability[negative][:, None, None]

        # Z = 2^N cosh^bonds(K) z, where z is a polynomial in w: 1 plus a term ±w^l for each closed
        # graph of l bonds. The numerator of <S_i S_j> = n_ij/z is one too. On the cube the
        # degrees are at most 8 and 9, so the series through K⁹ gives both in full.
        log_z = [N*c for c in in_w(run["log Z"])]
        for n in range(2, 10, 2):
            log_z[n] -= Fraction(bonds, n)  # log cosh K = w²/2 + w⁴/4 + ...
        z = [Fraction(1)]
        for n in range(1, 10):
            z.append(sum(k*log_z[k]*z[n-k] for k in range(1, n+1))/n)
        one_over_z = [Fraction(1)]
        for n in range(1, 15):
            one_over_z.append(-sum(z[k]*one_over_z[n-k] for k in range(1, min(n, 9)+1)))

        for i, j, series in run["correlations"]:
            numerator = np.convolve(z, in_w(series))[:10]
            correlation = np.convolve(numerator, one_over_z)[:15]
            square = np.convolve(correlation, correlation)[:15]
            for quantity, values in (("chi", correlation), ("overlap", square)):
                M[quantity][:, :, i, j] += np.multiply.outer(values, weight[quantity][:, i, j])/Fraction(2**bonds)
                M[quantity][:, :, j, i] = M[quantity][:, :, i, j]

    for quantity, matrix in M.items():
        # Solve M u = (1, 1, ..., 1) in powers of w and x. The sum of u is the sum of all elements of M⁻¹.
        # Its w⁰ term is the number of sites, which is left out.
        u = np.zeros((15, 8, N), dtype=object)
        u[0, 0] = 1
        for n in range(1, 15):
            for m in range(8):
                u[n, m] = -sum(matrix[k, l] @ u[n-k, m-l] for k in range(1, n+1) for l in range(m+1))
        total[name, quantity] = u.sum(axis=2)
        total[name, quantity][0] = 0

series = {}
for quantity in ("chi", "overlap"):
    # Subtract from each cluster the smaller ones it contains.
    bond = total["bond", quantity]
    square = total["square", quantity] - 4*bond
    two_squares = total["two squares", quantity] - 7*bond - 2*square
    cube = total["cube", quantity] - 12*bond - 6*square
    for d in (3, 4, 5):
        inverse = d*bond + comb(d, 2)*(square + 2*two_squares) + comb(d, 3)*cube
        chi = np.zeros((15, 8), dtype=object)  # the reciprocal of 1 + inverse
        chi[0, 0] = 1
        for n in range(1, 15):
            chi[n] = -sum(np.convolve(inverse[k], chi[n-k])[:8] for k in range(1, n+1))
        for m in range(8):
            series[f"d{d}", f"{quantity}{m}"] = chi[:, m]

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
