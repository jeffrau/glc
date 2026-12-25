"""Compare with Stanley, Phys. Rev. Lett. 20, 150 (1968), Tables I and II.

The paper expands the susceptibility over its Curie value and the energy per spin in
w = I₁(2j)/I₀(2j), Eqs. (7) and (11). With z neighbours and σ = z - 1,
    χ̄ = [1 - (σ-1)w - σw² + Σ D_n wⁿ] / (1 - σw)²,   E = -(J/w) Σ B_n wⁿ.
The tables give D_n and B_n for any lattice from the number per site of polygons, p_n for
n steps, and of graphs with more than one loop. The honeycomb lattice has z = 3. Up to ten
bonds its only such graphs are the hexagon, p₆ = 1/2, and the outline of two adjacent
hexagons, p₁₀ = 3/2, so that
    D₆ = -12p₆ = -6,  D₇ = -6p₆ = -3,  D₈ = 15p₆ = 15/2,  D₉ = 7p₆/2 = 7/4,
    B₂ = 3,  B₆ = 12p₆ = 6,  B₈ = -18p₆ = -9,  B₁₀ = 20p₁₀ + 2p₆ = 31.
reference.csv lists the resulting coefficients of wⁿ in χ̄ and in -E/J.
"""
import csv
import json
from fractions import Fraction
from math import factorial

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

# At infinite temperature <(Sˣ)²> = 1/2, so χ̄ = 2Tχ.
chi = [2*Fraction(c) for c in result["T chi"]]
# With J = 1, -E = d(log Z)/dj.
log_Z = [Fraction(c) for c in result["log Z"]]
energy = [n*log_Z[n] for n in range(1, len(log_Z))]

def times(a, b):
    """Product of two power series through j⁹."""
    return [sum(a[i]*b[n-i] for i in range(n+1)) for n in range(10)]

# w(j) from the power series of the Bessel functions, by w I₀(2j) = I₁(2j).
I0 = [Fraction(n % 2 == 0, factorial(n//2)**2) for n in range(10)]
I1 = [Fraction(n % 2, factorial(n//2)*factorial((n+1)//2)) for n in range(10)]
w = []
for n in range(10):
    w.append(I1[n] - sum(w[i]*I0[n-i] for i in range(n)))

# Change variable from j to w. The leading term of wⁿ is jⁿ, so the lowest remaining
# coefficient in j is the next one in w. Subtract that term and go on.
series = {}
for name, remainder in [("chi", chi), ("energy", energy)]:
    series[name] = []
    power = [1] + [0]*9  # wⁿ in powers of j
    for n in range(10):
        c = remainder[n]
        series[name].append(c)
        remainder = [r - c*p for r, p in zip(remainder, power)]
        power = times(power, w)

for row in reference:
    calculated = series[row["observable"]][int(row["power"])]
    residual = calculated - Fraction(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= Fraction(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
