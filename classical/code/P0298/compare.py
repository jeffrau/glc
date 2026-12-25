"""Compare with Dimitrova, arXiv:1104.0037v2 (2013), Eq. (21).

The equation lists F(β) = -T [log Z] per site for J = 1, where [...] is the average over the
bonds. The term -T log 2 is left out. The paper goes to β^29. This goes to β^17, that is
[log Z] through β^18.

For given bonds, with t = tanh(βJ_xy), Eqs. (6) and (19) give
    log Z = N log 2 + Σ_<xy> log cosh(βJ_xy) + log(1 + Σ_loops Π t),
where each loop is a set of bonds that meet in even numbers at every site. The last term is a sum
over clusters of bonds that cannot be cut at a single site. Odd powers of J_xy average to zero, so
a cluster of l bonds starts at β^(2l). Those with at most nine bonds are
    rings of 4, 6 and 8 bonds,
    two rings that share one bond, 4 + 4 (seven bonds in total) and 4 + 6 (nine bonds).
"""
import csv
import json
from fractions import Fraction
import numpy as np

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

def multiply(a, b):
    """Product of two series in β, through β^18."""
    return np.convolve(a, b)[:19]

def power(a, n):
    return a if n == 1 else multiply(a, power(a, n-1))

def average(a):
    """Replace β^n by [J^n] β^n = (n-1)!! β^n for even n, and by 0 for odd n."""
    return np.array([c*np.prod(range(1, n, 2), dtype=object) if n % 2 == 0 else 0
                     for n, c in enumerate(a)], dtype=object)

# One bond with J = 1 has log Z = 2 log 2 + log cosh β. GLC leaves out the logarithms of 2.
log_cosh = np.array([Fraction(c) for c in result["bond"]])
tanh = np.append(np.arange(1, 19)*log_cosh[1:], 0)  # d/dβ log cosh β, odd in β
t2 = average(power(tanh, 2))
t4 = average(power(tanh, 4))

# Number of rings per site. For equal bonds, in v = tanh β,
#   log Z/N - log 2 - 2 log cosh β = rings₄ v⁴ + rings₆ v⁶ + (rings₈ - rings₄/2 - pairs₄₄) v⁸ + ...
# A square gives log(1 + v⁴) = v⁴ - v⁸/2 + ... Two squares sharing a bond add
#   log(1 + 2v⁴ + v⁶) - 2 log(1 + v⁴) - log(1 + v⁶) = -v⁸ + ...
lattice = [Fraction(c) for c in result["square"]] - 2*log_cosh[:9]
loops = [Fraction(0)]*9
for c in reversed(lattice):  # Substitute β = v + v³/3 + v⁵/5 + ...
    loops = [c] + [sum(loops[n-k]/k for k in range(1, n+1, 2)) for n in range(1, 9)]
rings = {4: loops[4], 6: loops[6]}
pairs_44 = rings[4]*4/2  # Each square has a neighbour across each of its four bonds.
pairs_46 = rings[6]*6    # So has each six-bond ring, the outline of two squares.
rings[8] = loops[8] + rings[4]/2 + pairs_44

log_Z = 2*average(log_cosh)
# A ring: [log(1 + Π t)] = -[Π t²]/2 - [Π t⁴]/4 - ...
for l, number in rings.items():
    log_Z = log_Z - number*power(t2, l)/2
log_Z = log_Z - rings[4]*power(t4, 4)/4  # β^16. Longer rings start at β^24.

# Two rings that share a bond are three paths between the same two sites. With A for the shared
# bond and B, C for the products of t along the other two paths, this cluster adds
#   [log(1 + AB + AC + BC) - log(1 + AB) - log(1 + AC) - log(1 + BC)]
#     = 2 [A²B²C²] - (3/2) [A⁴B²C²] + ...
log_Z = log_Z + pairs_44*(2*power(t2, 7) - Fraction(3, 2)*multiply(t4, power(t2, 6)))
log_Z = log_Z + pairs_46*2*power(t2, 9)

for row in reference:
    calculated = -log_Z[int(row["power"]) + 1]  # F = -[log Z]/β
    residual = calculated - Fraction(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= Fraction(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
