"""Compare with Singh and Chakravarty, Phys. Rev. B 36, 559 (1987), in powers of w = tanh²(J/kT).

chi    Table I, χ = (1/N) Σ_ij [<S_i S_j>²] on the hypercubic lattices with d = 2, 3, 4
four   Eq. (3.5), χ' = (1/N) Σ_ij [<S_i S_j>²]² for d = 3
logz   F₁/N for d = 3, printed after Eq. (3.6). This is [ln Z]/N without its first two terms,
       ln 2 + d ln cosh(J/kT). See Eq. (3.4) of part I, Phys. Rev. B 36, 546 (1987).

Star-graph expansion. On a finite graph let M_ij = [<S_i S_j>²]. If two parts of the graph
share only site c, then M_ij = M_ic M_cj for i and j on different sides. It follows that
    φ = Σ_ij (M⁻¹)_ij - (number of sites)
is the sum of its values for the parts. The same is true for M_ij = [<S_i S_j>²]². So
    1/χ = 1 + Σ_g (number of graphs g per site) × (weight of g)
runs over star graphs only. The weight of g is φ minus the weights of the smaller star
graphs inside g. The average of ln Z has an expansion of the same form.
On each graph ln Z follows from d ln Z/dK = Σ_<ij> (sign of J_ij) <S_i S_j>, K = J/kT.
The correlations are known through K¹³, so this gives ln Z through K¹⁴, which is w⁷.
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

def reciprocal(a):
    """1/a for a power series that starts with 1."""
    b = [Fraction(1)]
    for n in range(1, len(a)):
        b.append(-sum(a[k]*b[n-k] for k in range(1, n+1)))
    return b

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
    n = 1 + max(j for _, j, _ in runs[0]["pairs"])
    # Average over the signs, which are all equally likely. Only powers of w = v² survive.
    logZ = np.zeros(8, dtype=object)
    square = np.zeros((8, n, n), dtype=object)  # [<S_i S_j>²] by power of w
    square[0] = np.eye(n, dtype=int)
    for run in runs:
        signs = {(i, j): sign for i, j, sign in run["bonds"]}
        slope = sum(signs.get((i, j), 0) * np.array([Fraction(c) for c in series])
                    for i, j, series in run["pairs"])  # d ln Z/dK
        # Integrate over K. The constant ln 2 for each site is left out.
        logZ += in_tanh([0] + [c/(k+1) for k, c in enumerate(slope)])[::2] / len(runs)
        for i, j, series in run["pairs"]:
            correlation = in_tanh(series)
            square[:, i, j] += times(correlation, correlation)[::2] / len(runs)
            square[:, j, i] = square[:, i, j]

    phi = {"logz": logZ}
    for name, M in (("chi", square), ("four", times(square, square))):  # element by element
        # Solve Σ_j M_ij x_j = 1 power by power. Then Σ_i x_i = Σ_ij (M⁻¹)_ij.
        x = [np.full(n, Fraction(1))]
        for k in range(1, 8):
            x.append(-sum(M[p] @ x[k-p] for p in range(1, k+1)))
        phi[name] = np.array([sum(y) for y in x])
        phi[name][0] -= n
    weight[graph] = {name: phi[name] - sum(count*weight[g][name] for g, count in inside[graph].items())
                     for name in phi}

series = {}
for d in (2, 3, 4):
    # Number of graphs per site. Each plane has one square and two rectangles of two squares.
    # In each cube 12 pairs of squares meet at an edge and give another two squares and ring
    # of six, and 4 more rings go round a body diagonal.
    planes, cubes = d*(d-1)//2, d*(d-1)*(d-2)//6
    per_site = {"bond": d, "square": planes, "ring of six": 2*planes + 16*cubes,
                "two squares": 2*planes + 12*cubes}
    for name in ("chi", "four"):
        inverse = sum(per_site[g]*weight[g][name] for g in per_site)
        inverse[0] = Fraction(1)
        series[f"glass{d}", name] = reciprocal(inverse)
    # Without the bond, which gives d ln cosh K.
    series[f"glass{d}", "logz"] = sum(per_site[g]*weight[g]["logz"] for g in per_site if g != "bond")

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
