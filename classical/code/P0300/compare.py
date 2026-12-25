"""Compare with Breuckmann, Placke and Roy, Phys. Rev. E 101, 022124 (2020), Tables I and IV.

χ = (1/N) Σ_ij <σ_i σ_j> in powers of v = tanh(J/T) for these columns:
  tri7, hept3, penta5, hexa6, hept7, oct8   {3,7}, {7,3}, {5,5}, {6,6}, {7,7}, {8,8}, Table I
  dode4, dode5                              {5,3,4}, {5,3,5}, Table IV

From clusters to the lattice. Let A_ij = <σ_i σ_j>. If two parts of a cluster share only site c,
then A_ij = A_ic A_cj for i and j in different parts. The sum of all elements of A⁻¹, less one per
site, is then the sum over the two parts. So 1/χ - 1 on the lattice is a sum over subgraphs that
cannot be cut at a single site: single bonds, and subgraphs with a ring as outline. W is the sum
over all subgraphs with a given outline. It starts at v^L for an outline of L bonds, and that first
term comes from the ring alone. s faces of p sides in a tree have an outline of 2 + s(p-2) bonds.

The paper goes further for three tilings, which needs larger groups of faces: {3,7} to v¹⁶ (v⁷ here),
{7,3} to v²⁴ (v¹⁶ here) and {5,5} to v¹⁷ (v¹⁴ here).

{5,3,k}: the numbers per site are counted here. Those printed in the paper's Table III are not used.

Disagreements:
  tri7, hept3     The paper has the headers of the first two columns exchanged. The coefficient of v
                  is the number of neighbours, q, but is 3 under {3,7} and 7 under {7,3}. With the
                  headers exchanged, all coefficients calculated here agree with Table I.
  dode4           Table III gives every {5,3,k} 12 neighbours per site. That is the number for the dual
                  lattices {k,3,5}, and {5,3,4} has 6. The printed numbers of pentagons, 6k/5, and of
                  pairs of pentagons, 3k(k-1), follow from the 12 and are twice the right ones here.
  dode5, v⁹, v¹⁰  {5,3,5} is its own dual and its row in Table III is right, but the table leaves out
                  the rings of 9 and 10 bonds.
  {5,3,6}         Not compared. Its sites lie at infinity and each has infinitely many neighbours, so
                  the series does not exist. Table III has 12 neighbours here too.
  hept7, v¹⁶, and oct8 from v¹⁶   Not explained. Only single faces and pairs of faces contribute.
                  The next outline has 17 bonds in {7,7} and 20 in {8,8}. The heptagon and the pair of
                  heptagons also give the paper's coefficients of {7,3}, to the same power.
"""
import csv
import json
from fractions import Fraction
from math import factorial
import numpy as np

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

def in_v(series):
    """Substitute J/T = v + v³/3 + v⁵/5 + ... The coefficients of vⁿ are integers."""
    out = [0]*len(series)
    for c in reversed(series):
        out = [c] + [sum(out[n-k]/k for k in range(1, n+1, 2)) for n in range(1, len(series))]
    return [round(c) for c in out]

def inverse_sum(name):
    """Sum of all elements of A⁻¹, less one per site."""
    pairs = result[name]
    N = pairs[-1][1] + 1
    A = np.zeros((len(pairs[0][2]), N, N), dtype=object)  # exact integers
    for i, j, series in pairs:
        A[:, i, j] = A[:, j, i] = in_v(series)
    x = [np.ones(N, dtype=object)]  # A⁻¹ applied to (1, 1, ...), one vector for each power of v
    for n in range(1, len(A)):
        x.append(-sum(A[j] @ x[n-j] for j in range(1, n+1)))
    return np.array([0] + [sum(xn) for xn in x[1:]], dtype=object)

def subtract(total, *parts):
    """Subtract (number, W) for the smaller outlines inside a cluster."""
    return total - sum(number*W[:len(total)] for number, W in parts)

# Single bond: A = [[1, v], [v, 1]], so the sum is 2/(1+v) - 2.
bond = np.array([0] + [2*(-1)**n for n in range(1, 20)], dtype=object)
ring = {p: subtract(inverse_sum(f"ring {p}"), (p, bond)) for p in (3, 5, 6, 7, 8, 9, 10, 14)}
polygons = {3: "triangles", 5: "pentagons", 6: "hexagons", 7: "heptagons", 8: "octagons"}
two = {p: subtract(inverse_sum(f"two {name}"), (2*p-1, bond), (2, ring[p]))
       for p, name in polygons.items()}
three = {name: subtract(inverse_sum(f"three {name}"), (3*p-2, bond), (3, ring[p]), (2, two[p]))
         for p, name in [(3, "triangles"), (5, "pentagons, touching"), (5, "pentagons, apart")]}
four = {name: subtract(inverse_sum(name), (9, bond), (4, ring[3]), (3, two[3]),
                       (threes, three["triangles"]))
        for name, threes in [("star", 3), ("fan", 2), ("strip", 2)]}
three_heptagons = subtract(inverse_sum("three heptagons"), (18, bond), (3, ring[7]), (3, two[7]))

def trees(p, s):
    """Number of ways to join s faces of p sides in a tree, per face of the lattice."""
    return Fraction(p*factorial((p-1)*s), factorial(s)*factorial((p-2)*s + 2))

def tiling(p, q):
    """Bonds, faces and pairs of faces sharing a bond, per site of {p,q}."""
    return [(Fraction(q, 2), bond), (Fraction(q, p), ring[p]), (Fraction(q, 2), two[p])]

F = Fraction
# Highest power, and all outlines up to that length with their numbers per site.
lattices = {
    # Each triangle is the middle of 3 groups of three and of 1 star. Each bond is the middle
    # of 2 fans and 2 strips. An outline of 7 bonds has five triangles, or seven around a site.
    "tri7": (7, tiling(3, 7) + [(F(7, 3)*3, three["triangles"]), (F(7, 3), four["star"]),
                                (F(7, 2)*2, four["fan"]), (F(7, 2)*2, four["strip"]),
                                (F(7, 3)*trees(3, 5) + 1, ring[7])]),
    "hept3": (16, tiling(7, 3) + [(1, three_heptagons)]),
    # Each pentagon is the middle of 5 groups of three of each kind.
    "penta5": (14, tiling(5, 5) + [(5, three["pentagons, touching"]), (5, three["pentagons, apart"]),
                                   (trees(5, 4), ring[14])]),
    "hexa6": (14, tiling(6, 6) + [(trees(6, 3), ring[14])]),
    "hept7": (16, tiling(7, 7)),
    "oct8": (19, tiling(8, 8))}
# {5,3,k}. The neighbours of a site are the corners of an octahedron for k = 4 and of an icosahedron
# for k = 5. Its edges are the pentagons and its triangles the dodecahedra that meet at the site.
# Each bond is in k pentagons. A dodecahedron has 20 sites, 20 rings of 9 bonds (three pentagons
# around a corner) and 36 rings of 10 bonds (30 around four pentagons, 6 around six).
for k, corners, edges, triangles in [(4, 6, 12, 8), (5, 12, 30, 20)]:
    bonds, dodecahedra = F(corners, 2), F(triangles, 20)
    lattices[f"dode{k}"] = 10, [(bonds, bond), (F(edges, 5), ring[5]), (bonds*k*(k-1)/2, two[5]),
                                (20*dodecahedra, ring[9]), (36*dodecahedra, ring[10])]

chi = {}
for name, (last, terms) in lattices.items():
    inverse = sum(number*W[:last+1] for number, W in terms)  # 1/χ - 1
    series = chi[name] = [1]
    for n in range(1, last+1):
        series.append(-sum(inverse[j]*series[n-j] for j in range(1, n+1)))

for row in reference:
    calculated = chi[row["model"]][int(row["power"])]
    residual = calculated - Fraction(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= Fraction(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
