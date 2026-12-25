"""Compare with Chan, Guttmann, Nickel and Perk, J. Stat. Phys. 145, 549 (2011), arXiv:1012.5272.

The files Triangle_v319.txt and Honeycomb_v638.txt (Ref. 43) list the reduced susceptibility
kT χ = Σ_r <σ_0 σ_r> in powers of v = tanh K.

On the honeycomb lattice the even powers are the correlations within one sublattice. "even"
takes these further by starting from the triangular lattice. Summing over the spin σ at the
centre of a honeycomb star gives a triangle,
    Σ_σ Π_i (1 + v_hc σ σ_i) = 2 (1 + v_tr³)⁻¹ Π_<ij> (1 + v_tr σ_i σ_j),
    v_hc² = v_tr/(1 - v_tr + v_tr²).
"""
import csv
import json
from fractions import Fraction

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

def times(a, b):
    """Product of two power series."""
    return [sum(a[j]*b[n-j] for j in range(n+1)) for n in range(min(len(a), len(b)))]

def substitute(a, x):
    """The power series a_0 + a_1 x + a_2 x² + ..., where x is a power series itself."""
    total = [Fraction(0)]*len(x)
    for c in reversed(a):
        total = times(total, x)
        total[0] += c
    return total

# T χ is a series in K = J/kT. Insert K = v + v³/3 + v⁵/5 + ...
chi = {}
for lattice, coefficients in result.items():
    K = [Fraction(n % 2, max(n, 1)) for n in range(len(coefficients))]
    chi[lattice] = substitute([Fraction(c) for c in coefficients], K)

# Summing over one honeycomb sublattice leaves the other, which is a triangular lattice.
# Solve v_tr = v_hc² (1 - v_tr + v_tr²) for v_tr as a series in v_hc².
v_tr = [0, 1]
for n in range(2, len(chi["tri_ising"])):
    v_tr.append(times(v_tr, v_tr)[n-1] - v_tr[n-1])
even = substitute(chi["tri_ising"], v_tr)  # Powers of v_hc².

# Both routes give the same even powers where they overlap.
assert even[:9] == chi["hon_ising"][::2]

series = {("tri_ising", "chi"): chi["tri_ising"], ("hon_ising", "chi"): chi["hon_ising"],
          ("hon_ising", "even"): {2*n: c for n, c in enumerate(even)}}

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
