"""Compare with Shapir and Aharony, J. Phys. C 15, 1361 (1982), Tables 3 and 4.

The tables list k_BT χ, averaged over the Gaussian fields, as a double series in K = βJ and
λ = [H²]/J². In reference.csv the observable g2 is the coefficient of λ², and the power is that of K.
Model d3 is the simple cubic lattice and dfcc is the FCC lattice.

Ten entries disagree. They look like errors in the tables.
    K⁷ in Table 4, all seven d. The print is too large by 2d(17/315 - 17/415), as if the x⁷
        coefficient of tanh x had been taken as -17/415 instead of -17/315.
    K⁶, d = 8. The print ends in 80.333 and the calculation in 89.333. This coefficient is a
        polynomial of degree 6 in d. The one fixed by the chain and the printed values for
        d = 2 to 6 ends in 89.4 at d = 8.
    λ²K⁷, FCC. 22156 is printed, and the graph weights in Table 1 give 22192 as calculated here.
        Without the term 6α²w³ of a single bond they give 22156.
    λK⁷, d = 5. -414922.666 is cut off after three decimals instead of rounded.
"""
import csv
import json
from fractions import Fraction
from math import comb, factorial

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

G = 10**21  # the exchange between copies in reproduce.py

def coefficient(chi, r, k):
    """The part of the coefficient of βʳ in chi that has k exchanges between copies."""
    # Times r! the coefficient is Σ_k a_k Gᵏ, with integers a_k far smaller than G.
    number = int(Fraction(chi[r])*factorial(r))
    for _ in range(k + 1):
        a = (number + G//2) % G - G//2  # the last digit, between -G/2 and G/2
        number = (number - a)//G
    return Fraction(a, factorial(r))

for row in reference:
    copies = result[row["model"][1:]]  # copies[R-1] is k_BT χ per spin for R copies
    k = int(row["observable"][1:])
    n = int(row["power"])
    # Each exchange between copies counts K², so Kⁿλᵏ has n - k exchanges in all.
    # They join at most k + 1 copies, so the coefficient is a polynomial in R of degree k.
    # Its value at R = 0 follows from those at R = 1, ..., k + 1.
    calculated = sum((-1)**(R-1)*comb(k+1, R)*coefficient(copies[R-1], n - k, k)
                     for R in range(1, k + 2))
    residual = calculated - Fraction(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= Fraction(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
