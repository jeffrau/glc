"""Compare with Hellmund and Janke, Comput. Phys. Commun. 147, 435 (2002), Fig. 1.

The figure shows r_n = a_n/a_(n-1), Eq. (9), for the coefficients of χ = Σ_n a_n vⁿ, v = tanh(J0/2kT).
The curves for dilution p = 0, 0.25 and 0.5 are multiplied by the critical point v_c, and p = 0.75
is not. Table 1 gives v_c = 0.21813 for p = 0. It has no value for p = 0.25 and 0.5, so there the
reference values are ratios to the point n = 5 on the same curve.

From clusters to the lattice. Let A_ij = [<σ_i σ_j>] be the average over the occupied bonds. If two
parts of a cluster share only site c, then A_ij = A_ic A_cj for i and j in different parts. The sum of
all elements of A⁻¹, less one per site, is then the sum over the two parts. So 1/χ - 1 on the lattice
is a sum over clusters that cannot be cut at a single site. Those with up to seven bonds are a bond, a
square, a ring of six and two squares that share an edge. All of them are parts of the last one.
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
    """Substitute K = v + v³/3 + v⁵/5 + ... in a series in K = J0/2kT."""
    out = [Fraction(0)]*len(series)
    for c in reversed(series):
        out = [Fraction(c)] + [sum(out[n-k]/k for k in range(1, n+1, 2)) for n in range(1, len(series))]
    return out

for run in result["clusters"]:
    run["bonds"] = {tuple(bond) for bond in run["bonds"]}
    run["correlations"] = [[i, j, in_v(c)] for i, j, c in run["correlations"]]

def inverse_sum(bonds, P):
    """Sum of the elements of A⁻¹, less one per site, in powers of v. P is the probability of a bond."""
    A = np.zeros((8, 6, 6), dtype=object)
    A[0] = np.eye(6, dtype=int)
    for run in result["clusters"]:
        if run["bonds"] <= bonds:
            n = len(run["bonds"])
            for i, j, correlation in run["correlations"]:
                A[:, i, j] += P**n * (1 - P)**(len(bonds) - n) * np.array(correlation)
                A[:, j, i] = A[:, i, j]
    # Solve A u = (1, 1, ..., 1) order by order.
    u = [np.ones(6, dtype=int)]
    for n in range(1, 8):
        u.append(-sum(A[k] @ u[n-k] for k in range(1, n+1)))
    return np.array([0] + [u[n].sum() for n in range(1, 8)])

def diluted_chi(p):
    """Susceptibility of the simple cubic lattice through v⁷."""
    P = 1 - p
    everything = max((run["bonds"] for run in result["clusters"]), key=len)  # all seven bonds
    # Subtract from each cluster the smaller ones it contains.
    bond = inverse_sum({(0, 1)}, P)
    square = inverse_sum({(0, 1), (3, 4), (0, 3), (1, 4)}, P) - 4*bond
    ring = inverse_sum(everything - {(1, 4)}, P) - 6*bond
    two_squares = inverse_sum(everything, P) - 7*bond - 2*square - ring
    # Numbers per site: a cube has 16 rings that use all three directions and a plane has two per
    # site. Of the four squares at a bond, any two make a pair.
    inverse = 3*bond + 3*square + (16 + 3*2)*ring + 3*6*two_squares
    chi = [Fraction(1)]
    for n in range(1, 8):
        chi.append(-sum(inverse[k]*chi[n-k] for k in range(1, n+1)))
    return chi

def ratios(a):
    return {n: a[n]/a[n-1] for n in range(1, len(a))}

pure = ratios(in_v(result["T chi"]))
curves = {"pure": {n: r*Fraction("0.21813") for n, r in pure.items()},
          "strong": ratios(diluted_chi(Fraction(3, 4)))}
for name, p in [("q2p25", Fraction(1, 4)), ("q2p50", Fraction(1, 2))]:
    r = ratios(diluted_chi(p))
    curves[name] = {n: r[n]/r[5] for n in r}

for row in reference:
    n = round(1/float(row["x"]))  # The horizontal axis is 1/n.
    calculated = float(curves[row["observable"]][n])
    residual = calculated - float(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
