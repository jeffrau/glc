"""Compare with Roder, Adler and Janke, Physica A 265, 28 (1999), Tables 1 and 2.

For R = J2/J1 = 1, 2, 4 and 10 the tables give, in powers of k = 2βJ1,
    -βf = ln[2 cosh(βJ1) cosh(βJ2)] + Σ_n a_n kⁿ,   χ = 1 + Σ_n b_n kⁿ,
averaged over the bonds. In terms of t = tanh(βJ) of each bond, for N sites,
    Σ a_n kⁿ = [ln P]/N,   Σ b_n kⁿ = 2 [Q/P]/N,   [...] = average over the bonds.
P is a sum over sets of bonds in which every site has an even number of bonds, and Q over sets
in which exactly two sites have an odd number. Each set contributes the product of its t.

The pure lattice of reproduce.py with every bond at the average [t] is right for each term of
ln P or Q/P in which no bond occurs twice. A bond that occurs j times has [t]ʲ there, where
[tʲ] is needed. The terms with such bonds are listed below and corrected one by one.
"""
import csv
import json
from collections import Counter
from fractions import Fraction
import numpy as np

with open("result.json") as f:
    pure = {name: [Fraction(c) for c in values] for name, values in json.load(f).items()}
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

order = 11  # the highest power of k in the tables

# Connected sets of bonds, one for each shape. A site is the complex number x + iy and a bond is
# the pair of its ends, the lower or left one first. The bonds of a connected set with no odd site
# (a loop) or two odd sites (a path) can be drawn as one line that uses no bond twice.
# A loop has at least 4 bonds. So a loop has at most 10 bonds here, and a path beside a loop 7.
def sites(bonds):
    return {v for bond in bonds for v in bond}

def shift(bonds, d):
    return frozenset((v + d, w + d) for v, w in bonds)

loops, paths = set(), set()

def draw(v, bonds):
    """Continue the line `bonds`, which runs from 0 to v."""
    n = len(bonds)
    if n and (v == 0 or n <= 7):
        corner = min(sites(bonds), key=lambda z: (z.real, z.imag))
        (loops if v == 0 else paths).add(shift(bonds, -corner))
    for step in (1, 1j, -1, -1j):
        w = v + step
        bond = (v, w) if step in (1, 1j) else (w, v)
        returns = n + 1 + abs(w.real) + abs(w.imag) <= 10  # can still close within 10 bonds
        if bond not in bonds and (n < 7 or returns):
            draw(w, bonds | {bond})

draw(0, frozenset())

def touching(fixed, shape):
    """All positions of a shape that share a site with the fixed set."""
    for d in {v - w for v in sites(fixed) for w in sites(shape)}:
        yield shift(shape, d)

def multiplicities(*sets):
    return tuple(sorted(Counter(bond for bonds in sets for bond in bonds).values()))

# Divide by P with the usual cluster expansion of a gas of loops that may not touch:
#     ln P  = Σ_a a - (1/2) Σ_(a,b) ab + ...           a, b, c loops
#     Q/P   = Σ_p p - Σ_(p,b) pb + (1/2) Σ_(p,b,c) φ pbc - ...     p a path
# The sums are over sets that touch. φ = 1 if two of the three pairs touch and 2 if all three do.
# The next terms have at least 12 bonds. The weights below are per site, those of b_n with the
# factor 2 of 2Q/P.
weights = {"a": Counter(), "b": Counter()}
for a in loops:
    for shape in loops:
        if len(a) + len(shape) <= order:
            for b in touching(a, shape):
                weights["a"][multiplicities(a, b)] -= Fraction(1, 2)
for p in paths:
    for shape in loops:
        if len(p) + len(shape) > order:
            continue
        for b in touching(p, shape):
            weights["b"][multiplicities(p, b)] -= 2
            for other in loops:
                if len(p) + len(shape) + len(other) <= order:
                    for c in touching(p | b, other):
                        if sites(c) & sites(p):
                            phi = 2 if sites(c) & sites(b) else 1
                        else:
                            phi = 2  # φ = 1, and the same with b and c exchanged
                        weights["b"][multiplicities(p, b, c)] += phi

# Power series in k through k¹¹.
def multiply(a, b):
    return np.convolve(a, b)[:order + 1]

def powers(a):
    result = [np.array([Fraction(1)] + [Fraction(0)]*order)]
    for _ in range(order):
        result.append(multiply(result[-1], a))
    return result

def tanh(R):
    """tanh(Rk/2), from its derivative (R/2)(1 - tanh²)."""
    t = [Fraction(0)]
    for n in range(order):
        square = sum(t[j]*t[n - j] for j in range(n + 1))
        t.append(Fraction(R, 2)*((n == 0) - square)/(n + 1))
    return np.array(t)

# Remove 2 ln cosh(k/2) from ln Z. Its derivative is tanh(k/2).
t1 = tanh(1)
pure["a"] = [0] + [pure["log Z"][n] - t1[n - 1]/n for n in range(1, order + 1)]
pure["b"] = pure["chi"]

series = {}
for R in (1, 2, 4, 10):
    mean = [(x + y)/2 for x, y in zip(powers(t1), powers(tanh(R)))]  # [tʲ]
    # A pure lattice with tanh(k'/2) = [t] has k' = 2 atanh [t].
    power = powers(mean[1])  # [t]ʲ
    k_pure = powers(sum(2*power[j]/j for j in range(1, order + 1, 2)))
    for name in ("a", "b"):
        total = sum(c*x for c, x in zip(pure[name], k_pure))
        for bonds, weight in weights[name].items():
            average = power[0]
            for j in bonds:
                average = multiply(average, mean[j])
            total = total + weight*(average - power[sum(bonds)])
        series[f"R={R}", name] = total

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
