"""Compare with Lobe, Janke and Binder, Eur. Phys. J. B 7, 283 (1999), Table 1.

The table lists c_i in K_c² = (p²/2d) [1 + c_1/(2d) + c_2/(2d)² + ...], Eq. (8), which solves
1/χ = 0 order by order. The susceptibility, Eq. (4), is
    χ = (1/N) Σ_ij [<(p δ(S_i, S_j) - 1)/(p - 1)>²],
where [...] is the average over the signs of the bonds.

1/χ - 1 is a sum over clusters of bonds that cannot be cut at a single site. A cluster of e bonds
starts at K^(2e). Apart from the single bond it closes on itself, so it uses at most e/2 directions
and appears at most d^(e/2) times per site. With K² ~ 1/d it counts from order (1/d)^(e/2).
So only single bonds, squares and six-site rings matter through (1/d)³.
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

def multiply(a, b):
    """Product of two power series, to the length of the first."""
    return np.convolve(a, b)[:len(a)]

def power(a, n):
    out = np.array([Fraction(1)] + [Fraction(0)]*(len(a) - 1))
    for _ in range(n):
        out = multiply(out, a)
    return out

def reciprocal(a):
    """1/a for a series that starts with 1."""
    out = [Fraction(1)]
    for n in range(1, len(a)):
        out.append(-sum(a[k]*out[n-k] for k in range(1, n+1)))
    return np.array(out)

# 1. Number of rings of l = 4 and 6 sites, per site. In v = tanh K, log Z per site of the uniform
# Ising model is log 2 + d log cosh K + Σ_l (number of rings) v^l through v⁶.
rings = {}
for d, log_Z in result["lattice"].items():
    in_v = [Fraction(0)]*7
    for c in reversed(log_Z):  # Substitute K = v + v³/3 + v⁵/5 + ...
        in_v = [Fraction(c)] + [sum(in_v[n-k]/k for k in range(1, n+1, 2)) for n in range(1, 7)]
    for l in (4, 6):
        rings[int(d), l] = in_v[l] - Fraction(int(d), l)  # log cosh K = v²/2 + v⁴/4 + v⁶/6 + ...

# Binomials C(d, 2) and C(d, 3) as polynomials in d.
C2 = np.array([0, Fraction(-1, 2), Fraction(1, 2), 0])
C3 = np.array([0, Fraction(1, 3), Fraction(-1, 2), Fraction(1, 6)])
# A ring uses two or three directions. The cubic lattice has three planes.
number = {l: rings[2, l]*C2 + (rings[3, l] - 3*rings[2, l])*C3 for l in (4, 6)}

def root(p):
    """1, c_1, c_2, c_3 for the p-state model."""
    # 2. Transfer t(K) = (p <δ> - 1)/(p - 1) of a bond, with <δ> = d(log Z)/dK. The coefficient
    # of Kⁿ in log Z is an integer over pⁿ n!, because Z = p² (1 + (e^K - 1)/p).
    log_Z = [Fraction(round(Fraction(c)*p**n*factorial(n)), p**n*factorial(n))
             for n, c in enumerate(result["bond"][str(p)][1:], 1)]
    t = np.array([p*n*c/(p - 1) for n, c in enumerate(log_Z, 1)] + [Fraction(0)])
    t[0] -= Fraction(1, p - 1)
    # The K¹² term of t is left at zero. It never enters, because t starts at K and [t] at K².
    # Averages [tⁿ] over the two signs of K, in powers of K².
    h = [power(t, n)[::2] for n in range(7)]

    # 3. Sum of the elements of the inverse of the matrix A_ij = [<...>²], less one for each site.
    # A bond gives 2/(1 + [t²]) - 2.
    one = power(h[0], 0)
    bond = 2*(reciprocal(one + h[2]) - one)

    # Two sites of a ring are joined by paths of r and l - r bonds, with transfers A and B:
    #     correlation = (A + B + (p - 2)AB)/(1 + (p - 1)AB).
    # The numerator squared, as {(power of A, power of B): coefficient}:
    square = {(2, 0): 1, (0, 2): 1, (1, 1): 2, (2, 1): 2*(p - 2), (1, 2): 2*(p - 2), (2, 2): (p - 2)**2}
    ring = {}
    for l in (4, 6):
        row = one.copy()  # Sum of a row of A. It is the same for every site.
        for r in range(1, l):
            for (a, b), c in square.items():
                for j in range(3):  # 1/(1 + x)² = Σ_j (j + 1)(-x)^j. Terms with j > 2 start beyond K¹².
                    average = multiply(power(h[a+j], r), power(h[b+j], l-r))
                    row += c*(j + 1)*(1 - p)**j*average
        ring[l] = l*(reciprocal(row) - one) - l*bond  # A ring contains l bonds.

    # 4. 1/χ = 1 + d bond + Σ_l number_l(d) ring_l. Put d = 1/(2u) and K² = p² u x. Each round
    # x → x + 1/χ gives one more power of u in x = 1 + c_1 u + c_2 u² + ...
    x = np.array([Fraction(1), Fraction(0), Fraction(0), Fraction(0)])
    for _ in range(3):
        inverse_chi = power(x, 0)
        for count, weight in [([0, 1, 0, 0], bond), (number[4], ring[4]), (number[6], ring[6])]:
            for i in range(1, 4):
                for j in range(i, i + 4):  # d^i K^(2j) = p^(2j) u^(j-i) x^j / 2^i
                    term = count[i]*weight[j]*Fraction(p**(2*j), 2**i)*power(x, j)
                    inverse_chi[j-i:] += term[:4-(j-i)]
        x = x + inverse_chi
    return x

calculated_root = {f"potts{p}": root(int(p)) for p in result["bond"]}

for row in reference:
    calculated = calculated_root[row["model"]][int(row["power"])]
    residual = calculated - Fraction(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= Fraction(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
