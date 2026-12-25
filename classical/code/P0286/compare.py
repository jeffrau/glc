"""Compare with Rietman, Nienhuis and Oitmaa, J. Phys. A 25, 6577 (1992), Table 1.

The table lists a_n and b_n of Eqs. (4.1) and (4.2) in powers of x = tanh K, per site of the bulk,
    logz  -βf = ln 2 + (v/2) ln cosh K + Σ a_n xⁿ
    chi     χ = Σ_j <S_0 S_j> = 1 + Σ b_n xⁿ
tri7 is the (7, 3) lattice with v = 7 and triangles. penta5 is (5, 5) with v = 5 and pentagons.

From patches to the lattice. If two parts of a cluster share only site c, then G_ij = <S_i S_j> is
G_ic G_cj for i and j in different parts, and ln Z is a sum over the parts. The sum of all elements
of G⁻¹, less one per site, is then also the sum over the two parts. So both ln Z and 1/χ - 1 are
sums over clusters that cannot be cut at a single site. These are single bonds, and closed outlines
around a patch of faces with some or none of the bonds inside. A cluster of L bonds starts at xᴸ,
so all patches with outlines up to the last order are needed. The outline of s faces joined
like a tree has 2 + (f-2)s bonds, and that of seven triangles around a site has 7. Patches with the
longest outlines, 7 bonds for tri7 and 14 for penta5, count only through the outline, which is a ring.
"""
import csv
import json
from fractions import Fraction
import numpy as np

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

def in_x(series):
    """Substitute K = x + x³/3 + x⁵/5 + ... in a series in K."""
    out = [Fraction(0)]*len(series)
    for c in reversed(series):
        out = [Fraction(c)] + [sum(out[n-k]/k for k in range(1, n+1, 2)) for n in range(1, len(series))]
    return np.array(out)

# Number of each patch per site. There are v/2 bonds and v/f faces per site. "ring" stands for all
# patches with the longest outline.
number = {
    "tri7": {
        "bond": Fraction(7, 2), "face": Fraction(7, 3), "two faces": Fraction(7, 2),
        "three faces": 3*Fraction(7, 3),  # any two sides of the middle triangle
        "four, star": Fraction(7, 3),
        "four, zigzag": 2*Fraction(7, 2), "four, fan": 2*Fraction(7, 2),  # around the middle bond
        # Five triangles: per face 12 chains and 6 stars with a longer arm. Seven triangles: one per site.
        "ring": (12 + 6)*Fraction(7, 3) + 1,
    },
    "penta5": {
        "bond": Fraction(5, 2), "face": 1, "two faces": Fraction(5, 2),
        "three faces, fan": 5, "three faces, open": 5,  # adjacent or separate sides of the middle face
        # Four pentagons: 10 stars per face and 4 × 4 chains per bond.
        "ring": 10 + 16*Fraction(5, 2),
    },
}
# Smaller patches inside each patch, apart from its bonds.
inside = {
    "bond": {}, "ring": {}, "face": {},
    "two faces": {"face": 2},
    "three faces": {"face": 3, "two faces": 2},
    "three faces, fan": {"face": 3, "two faces": 2},
    "three faces, open": {"face": 3, "two faces": 2},
    "four, star": {"face": 4, "two faces": 3, "three faces": 3},
    "four, zigzag": {"face": 4, "two faces": 3, "three faces": 2},
    "four, fan": {"face": 4, "two faces": 3, "three faces": 2},
}

series = {}
for lattice, clusters in result.items():
    weight = {}
    for name in inside:
        if name not in clusters:
            continue
        cluster = clusters[name]
        N, order = cluster["sites"], len(cluster["log Z"]) - 1

        # ln Z without a factor cosh K for each bond. ln cosh K = x²/2 + x⁴/4 + ...
        log_z = in_x(cluster["log Z"])
        for n in range(2, order+1, 2):
            log_z[n] -= Fraction(cluster["bonds"], n)

        G = np.zeros((order+1, N, N), dtype=object)  # The first index is the power of x.
        G[0] = np.eye(N, dtype=int)
        for i, j, correlation in cluster["correlations"]:
            G[:, i, j] = G[:, j, i] = in_x(correlation)
        # Solve G u = (1, 1, ..., 1) in powers of x. The sum of u is the sum of all elements of G⁻¹.
        # Its x⁰ term is the number of sites, which is left out.
        u = [np.ones(N, dtype=int)]
        for n in range(1, order+1):
            u.append(-sum(G[k] @ u[n-k] for k in range(1, n+1)))
        inverse = np.array([0] + [u[n].sum() for n in range(1, order+1)])

        weight[name] = np.array([log_z, inverse])
        if name != "bond":
            weight[name] -= cluster["bonds"]*weight["bond"]
        for smaller, n in inside[name].items():
            weight[name] -= n*weight[smaller]

    log_z, inverse = sum(number[lattice][name]*weight[name] for name in weight)
    chi = [Fraction(1)]  # the reciprocal of 1 + inverse
    for n in range(1, len(inverse)):
        chi.append(-sum(inverse[k]*chi[n-k] for k in range(1, n+1)))
    series[lattice, "logz"], series[lattice, "chi"] = log_z, chi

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
