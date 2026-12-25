"""Compare with Rushbrooke, J. Math. Phys. 5, 1106 (1964), Eqs. (15), (19) and Table I.

The free energy per site is a sum over connected graphs with m vertices,
    -F/NkT = Σ_mτ f_mτ (N_mτ/N) pᵐ,    Eq. (19),
where p is the probability that a site is occupied, N_mτ/N is the number of times the graph
occurs on the lattice, per site, and f_mτ follows from the partition functions Q of the finite
clusters. The susceptibility kTχ is a sum of the same form. Compare the coefficients of pᵐ Kⁿ,
with K = J/2kT. The model "bcc,4" is the bcc lattice at m = 4.

The paper has N_mτ in Table I but no numbers for the Ising model. reference.csv has Table I times
the exact f_mτ, for ln Q
    f_2 = ln cosh K,  f_4d = ln(1 + tanh⁴K),  f_3a = f_4a = f_4b = 0,
and for kTχ, through K³ and in units of (gβ/2)², with β the Bohr magneton,
    f_2 = 2 tanh K,  f_3a = 2 tanh²K,  f_4a = 2 tanh³K,  f_4b = f_4d = 0.
Here the N_mτ are counted on the lattice and the f_mτ come from GLC's clusters.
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

neighbours = {
    "chain":  [(1,), (-1,)],
    "square": [(1, 0), (-1, 0), (0, 1), (0, -1)],
    "sc":     [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)],
    "bcc":    list(product([1, -1], repeat=3)),
}
# Each graph with the number of ways in which it can be put on itself.
graphs = {
    "2":  ([(0, 1)], 2),
    "3a": ([(0, 1), (1, 2)], 2),
    "4a": ([(0, 1), (1, 2), (2, 3)], 2),
    "4b": ([(0, 1), (0, 2), (0, 3)], 6),
    "4d": ([(0, 1), (1, 2), (2, 3), (3, 0)], 8),
}

def placements(edges, vectors):
    """Ways to put a graph on the lattice, with vertex 0 at the origin and no site used twice."""
    placed = [[(0,)*len(vectors[0])]]
    for i, j in edges:
        if j == 0:  # The last edge of the square closes it.
            placed = [r for r in placed if tuple(-x for x in r[i]) in vectors]
        else:
            placed = [r + [tuple(map(sum, zip(r[i], v)))] for r in placed for v in vectors]
            placed = [r for r in placed if r[-1] not in r[:-1]]
    return len(placed)

def powers_of_K(series):
    """ln Q and kTχ. χ starts at 1/kT, so kTχ is shifted by one power."""
    return {"logZ": np.array([Fraction(c) for c in series["ln Q"]][:5]),
            "chi": np.array([Fraction(c) for c in series["chi"]][1:])}

per_site = {name: powers_of_K(series) for name, series in result["clusters"].items()}
f_m = {}
for quantity in ["logZ", "chi"]:
    Q = {name: int(name[0])*per_site[name][quantity] for name in graphs}
    # Eq. (15) solved for f. A single site has no term in K, so f_1 is left out.
    f2 = Q["2"]
    f3a = Q["3a"] - 2*f2
    f4a = Q["4a"] - 2*f3a - 3*f2
    f4b = Q["4b"] - 3*f3a - 3*f2
    f4d = Q["4d"] - 4*f4a - 4*f3a - 4*f2
    f_m[quantity] = {"2": f2, "3a": f3a, "4a": f4a, "4b": f4b, "4d": f4d}

coefficient = {}  # for each lattice, m and quantity, the coefficients of pᵐ in powers of K
for lattice, vectors in neighbours.items():
    for quantity in f_m:
        for m in "234":
            coefficient[f"{lattice},{m}", quantity] = sum(
                Fraction(placements(edges, vectors), symmetry) * f_m[quantity][name]
                for name, (edges, symmetry) in graphs.items() if name[0] == m)

# At p = 1 the sum over m gives the full lattice, through K⁴ for ln Q and K³ for kTχ.
difference = 0
for lattice, series in result["lattices"].items():
    for quantity, order in [("logZ", 4), ("chi", 3)]:
        total = sum(coefficient[f"{lattice},{m}", quantity] for m in "234")
        difference = max(difference, *abs(total - powers_of_K(series)[quantity])[1:order+1])
print("largest difference from the full lattice at p = 1:", difference)

for row in reference:
    calculated = coefficient[row["model"], row["observable"]][int(row["power"])]
    residual = calculated - Fraction(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if residual == 0 else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
