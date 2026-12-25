"""Compare with Aarão Reis and Riera, Phys. Rev. E 49, 2579 (1994), Tables I and II.

The tables list d_n and ρ_n in powers of v = tanh βJ, per site of the infinite carpet,
    chi  χ/(βN) = (1/N) Σ_ij <S_i S_j> = 1 + Σ d_n vⁿ,  Eq. (3)
    mu      μ_2 = (1/N) Σ_ij (r_i - r_j)² <S_i S_j> = Σ ρ_n vⁿ,  Eqs. (4) and (5)

From patches to the carpet. Cut the carpet into tiles of L × L smallest squares. A term of order n
comes from a connected graph of at most n bonds. With n < L it fits in the tiles that meet at one
corner. So the sum over graphs runs over single tiles, two tiles side by side, two tiles on
a diagonal, three and four tiles, each without the graphs that fit in fewer tiles.

The two carpets with b = 7 disagree at every order. Fig. 1 calls the one with nine separate holes
(c7s) "high lacunarity" and the one with a large central hole (c7b) "low lacunarity", and the columns
h and l are compared accordingly. With the two columns exchanged all terms agree. Already the
first coefficient, the average number of neighbours, is 182/47 for separate holes and 117/31 for
a central one. On p. 2583 the paper contrasts the column l with earlier work on central holes.
So it is the caption of Fig. 1 that has the two names reversed.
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
    """Substitute K = v + v³/3 + v⁵/5 + ... in a series in K = βJ."""
    out = [Fraction(0)]*len(series)
    for c in reversed(series):
        out = [Fraction(c)] + [sum(out[n-k]/k for k in range(1, n+1, 2)) for n in range(1, len(series))]
    return np.array(out)

series = {}
for name, carpet in result.items():
    b, pattern = carpet["b"], [tuple(square) for square in carpet["pattern"]]

    def inside(*squares):
        """How many times a group of squares occurs within the b × b pattern."""
        return sum(all((x+i, y+j) in pattern for i, j in squares) for x, y in pattern)

    # How often tiles meet, per tile. Tiles are arranged like the smallest squares. Two squares side by
    # side are in one b × b pattern, or in two patterns side by side. The rim of a pattern has no
    # holes, so the second case has b places. With s squares per pattern, s p = inside + b p.
    s = len(pattern)
    side = Fraction(inside((0, 0), (1, 0)), s - b)
    # The groups around a corner are in one pattern, across a side of two patterns (b-1 places, for sides
    # along x and along y), or at the corner of patterns that form the same group.
    diagonal, three, four = [Fraction(inside(*group) + 2*(b-1)*side)/(s - 1) for group in (
        [(0, 0), (1, 1)], [(0, 0), (1, 0), (0, 1)], [(0, 0), (1, 0), (0, 1), (1, 1)])]

    total = {}
    for quantity in ("chi", "mu"):
        X1, X2, Xd, X3, X4 = [in_v(carpet["patches"][patch][quantity])
                              for patch in ("one tile", "side by side", "diagonal", "three", "four")]
        # Subtract the graphs that fit in fewer tiles.
        X2 = X2 - 2*X1
        Xd = Xd - 2*X1
        X3 = X3 - 3*X1 - 2*X2 - Xd
        X4 = X4 - 4*X1 - 4*X2 - 2*Xd - 4*X3
        # Pairs lie along x or y, diagonals along two directions, and three tiles in four orientations.
        total[quantity] = X1 + 2*side*X2 + 2*diagonal*Xd + 4*three*X3 + four*X4
    sites = total["chi"][0]  # per tile, since S_i² = 1
    series[name, "chi"] = total["chi"]/sites
    series[name, "mu"] = total["mu"]/sites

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
