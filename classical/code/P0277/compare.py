"""Compare with Haake, Lewenstein and Wilkens, Z. Phys. B 54, 333 (1984), Eqs. (5.2) and (5.4).

The equations give the couplings of the cell spins μ,
    -H' = const + (K₁' Σ_(first) + K₂' Σ_(second) + K₃' Σ_(third)) μ_i μ_j + h₀' Σ_i μ_i
          + (h₁' Σ_(triangles) + h₂' Σ_(bent paths, 120°) + h₃' Σ_(straight paths)) μ_i μ_j μ_k,
from those of the original spins, to second order in K₁ and first order in the others. H has
the same terms with h₁, h₂ and h₃ as in Eq. (5.3).

The calculation gives different couplings to two kinds of bent path, because the lattice of
cells has only a threefold axis. The paper has a single h₂'. Its term ½p³h₃ is the mean of the
p³h₃ and 0 found here for the two kinds, so h₂' is taken to be the mean of the two.

reference.csv has the coefficients at four points: half (p = 1/2, f = -1, the majority rule),
quarter (1/4, 1), opposite (1/4, -3) and third (1/3, 0). For example, h2first is the
coefficient of h₀K₁ⁿ in h₂', h0second that of h₀K₂ and h1from2 that of h₂ in h₁'. K₂ and K₃
count as second order.
"""
import csv
import json
from fractions import Fraction
import numpy as np

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

# Pairs and triples on the triangular lattice, in a basis with an angle of 60°. Moving these
# over the lattice gives each pair or triple once.
pairs = [
    [[(0, 0), (1, 0)], [(0, 0), (0, 1)], [(0, 0), (1, -1)]],
    [[(0, 0), (1, 1)], [(0, 0), (2, -1)], [(0, 0), (1, -2)]],
    [[(0, 0), (2, 0)], [(0, 0), (0, 2)], [(0, 0), (2, -2)]]]
triangles = [[(0, 0), (1, 0), (0, 1)], [(0, 0), (1, 0), (1, -1)]]
# The two kinds of bent path. A threefold rotation does not take one into the other.
bent = [[(1, 0), (0, 0), (-1, 1)], [(-1, 1), (0, 0), (0, -1)], [(0, -1), (0, 0), (1, 0)]]
other_bent = [[(-x, -y) for x, y in path] for path in bent]
straight = [[(1, 0), (0, 0), (-1, 0)], [(0, 1), (0, 0), (0, -1)], [(1, -1), (0, 0), (-1, 1)]]

mu = np.array(result["patterns"])

def spin(x, y):
    """μ at the cell (x, y) steps away from each cell, for all patterns."""
    return np.roll(mu, (-x, -y), axis=(1, 2))

def sums(shapes):
    """Σ_shapes Π μ per cell, for each pattern."""
    return sum(np.prod([spin(x, y) for x, y in shape], axis=0).mean(axis=(1, 2)) for shape in shapes)

even = np.array([np.ones(len(mu))] + [sums(shapes) for shapes in pairs]).T
odd = np.array([sums(shapes) for shapes in ([[(0, 0)]], triangles, bent, other_bent, straight)]).T

misfit = []

def solve(terms, values):
    """The couplings that reproduce the values for all patterns."""
    couplings = np.linalg.lstsq(terms, values)[0]
    misfit.append(abs(terms @ couplings - values).max())
    return couplings

def magnetic(values):
    """h₀', h₁', h₂', h₃', with h₂' the mean over the two kinds of bent path."""
    h0, h1, h2, other_h2, h3 = solve(odd, values)
    return h0, h1, (h2 + other_h2)/2, h3

corners = [(0, 0), (1, 0), (0, 1)]

def cell_of(a, b):
    """The cell (x, y) that contains the lattice site (a, b) = (x - y, x + 2y) + corner."""
    for c, d in corners:
        if (b - d - a + c) % 3 == 0:
            y = (b - d - a + c)//3
            return a - c + y, y

calculated = {}
for name, runs in result.items():
    if name == "patterns":
        continue
    for coupling, n, label, power in [("K1", 1, "first", 1), ("K1", 2, "first", 2),
                                      ("K2", 1, "second", 2), ("K3", 1, "third", 2)]:
        for i, K in enumerate(solve(even, [run["log Z"][n-1] for run in runs[coupling]])):
            calculated[name, f"k{i}{label}", power] = K
        for i, h in enumerate(magnetic([run["M"][n] for run in runs[coupling]])):
            calculated[name, f"h{i}{label}", power] = h
    calculated[name, "h0first", 0] = magnetic([run["M"][0] for run in runs["K1"]])[0]

    # The terms in h₁, h₂ and h₃ at K = 0. The cells are then independent, so <σ_i σ_j σ_k> is a
    # product over cells of the average of the one, two or three spins that lie in it.
    for j, shapes in enumerate([triangles, bent + other_bent, straight], start=1):
        total = 0
        for shape in shapes:
            for c, d in corners:
                visited = [cell_of(a + c, b + d) for a, b in shape]
                product = 1
                for x, y in set(visited):
                    count = visited.count((x, y))
                    product = product*runs["averages"][count-1]*spin(x, y)**count
                total = total + product.mean(axis=(1, 2))
        for i, h in enumerate(magnetic(total)):
            calculated[name, f"h{i}from{j}", 0] = h

for row in reference:
    actual = calculated[row["model"], row["observable"], int(row["power"])]
    residual = actual - float(Fraction(row["source"]))
    row.update(actual=actual, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
# There are more patterns than couplings, so a small misfit shows that no others are needed.
print(f"largest misfit of the patterns {max(misfit):.1e}")
