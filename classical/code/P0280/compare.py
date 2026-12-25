"""Compare with Singh and Chakravarty, J. Appl. Phys. 61, 4095 (1987), Eq. (7).

    χ' = (1/N) Σ_ij [<S_i S_j>²]² = 1 + 6w² + 102w⁴ - 192w⁵ + ...,  w = tanh²(J/kT),
on the simple cubic lattice. The square brackets average over the signs of the bonds.

Star-graph expansion. On a finite graph let M_ij = [<S_i S_j>²]². If two parts of the graph
share only site c, then M_ij = M_ic M_cj for i and j on different sides. It follows that
    φ = Σ_ij (M⁻¹)_ij - (number of sites)
is the sum of its values for the parts, so
    1/χ' = 1 + Σ_g (number of graphs g per site) × (weight of g)
runs over star graphs only. The weight of g is φ minus the weights of the smaller star
graphs inside g.
"""
import csv
import json
from fractions import Fraction
import numpy as np

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

def times(a, b):
    """Product of two power series, cut at their order."""
    return np.array([sum(a[k]*b[n-k] for k in range(n+1)) for n in range(len(a))])

def in_tanh(series):
    """Turn a series in K = J/kT into one in v = tanh K, using K = v + v³/3 + v⁵/5 + ..."""
    K = [Fraction(n % 2, max(n, 1)) for n in range(15)]
    total = np.zeros(15, dtype=object)
    for c in reversed(series):
        total = times(total, K)
        total[0] += Fraction(c)
    return total

# Smaller star graphs inside each graph.
inside = {
    "bond": {},
    "square": {"bond": 4},
    "ring of six": {"bond": 6},
    "two squares": {"bond": 7, "square": 2, "ring of six": 1},
}
weight = {}
for graph, runs in result.items():
    n = 1 + max(j for _, j, _ in runs[0])
    square = np.zeros((8, n, n), dtype=object)  # [<S_i S_j>²] by power of w = v²
    square[0] = np.eye(n, dtype=int)
    for pairs in runs:  # all signs are equally likely
        for i, j, series in pairs:
            correlation = in_tanh(series)
            square[:, i, j] += times(correlation, correlation)[::2] / len(runs)
            square[:, j, i] = square[:, i, j]
    M = times(square, square)  # element by element

    # Solve Σ_j M_ij x_j = 1 power by power. Then Σ_i x_i = Σ_ij (M⁻¹)_ij.
    x = [np.full(n, Fraction(1))]
    for k in range(1, 8):
        x.append(-sum(M[p] @ x[k-p] for p in range(1, k+1)))
    phi = np.array([sum(y) for y in x])
    phi[0] -= n
    weight[graph] = phi - sum(count*weight[g] for g, count in inside[graph].items())

# Number of graphs per site. There are 3 planes, with one square and two rectangles of two
# squares in each. In each cube 12 pairs of squares meet at an edge and give another two
# squares and ring of six, and 4 more rings go round a body diagonal.
per_site = {"bond": 3, "square": 3, "ring of six": 2*3 + 12 + 4, "two squares": 2*3 + 12}
inverse = sum(per_site[g]*weight[g] for g in per_site)
chi = [Fraction(1)]
for n in range(1, 8):
    chi.append(-sum(inverse[k]*chi[n-k] for k in range(1, n+1)))

for row in reference:
    calculated = chi[int(row["power"])]
    residual = calculated - Fraction(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= Fraction(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
