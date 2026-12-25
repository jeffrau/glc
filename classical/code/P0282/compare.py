"""Compare with Singh and Fisher, J. Appl. Phys. 63, 3994 (1988), in powers of 1/σ, σ = 2d - 1.

signs, temperature   Eq. (6) for J_ij = ±J: k_B T̃_c/J = √σ (1 - 3.5/σ² - 10.5/σ³ - ...).
                     T̃_c is defined by J/(k_B T̃_c) = √w_c with w = [tanh²(J_ij/k_B T)].
general, leading     Eq. (8) for any symmetric law: w_c = (1/σ)(1 + 7/σ² + (24 - 3μ₂)/σ³ + ...),
general, kurtosis    the terms without and with μ₂ = [tanh⁴(J_ij/k_B T_c)]/w_c².
The paper gives two more orders of Eq. (6).

Star-graph expansion. On a finite graph let M_ij = [<s_i s_j>²]. If two parts of the graph
share only site c, then M_ij = M_ic M_cj for i and j on different sides. It follows that
    φ = Σ_ij (M⁻¹)_ij - (number of sites)
is the sum of its values for the parts, so
    1/χ_SG = 1 + Σ_g (number of graphs g per site) × (weight of g)
runs over star graphs only. The weight of g is φ minus the weights of the smaller star
graphs inside g. A bond has φ = 2/(1+w) - 2.
"""
import csv
import json
from fractions import Fraction
import numpy as np

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

def times(a, b):
    """Product of two power series, cut at their order."""
    return np.array([sum(a[k]*b[n-k] for k in range(n+1)) for n in range(len(a))])

def reciprocal(a):
    """1/a for a power series that starts with 1."""
    b = [Fraction(1)]
    for n in range(1, len(a)):
        b.append(-sum(a[k]*b[n-k] for k in range(1, n+1)))
    return np.array(b)

def in_tanh(series):
    """Turn a series in K = J/kT into one in v = tanh K, using K = v + v³/3 + v⁵/5 + ..."""
    K = [Fraction(n % 2, max(n, 1)) for n in range(13)]
    total = np.zeros(13, dtype=object)
    for c in reversed(series):
        total = times(total, K)
        total[0] += Fraction(c)
    return total

bond = np.array([0] + [2*(-1)**k for k in range(1, 7)])  # by power of w

def ring_weight(n, mu2):
    """Weight of a ring of n bonds, by power of w.

    The law here is J_ij = ±J with probability c = 1/μ₂ and 0 otherwise. Then w = c tanh²K
    and [tanh⁴(J_ij/kT)] = c tanh⁴K = μ₂ w². Through 1/σ³ no higher moment enters, so
    this law stands for all others with the same μ₂.
    """
    c = Fraction(1, mu2)
    M = np.zeros(7, dtype=object)
    M[0] = 1
    for r in range(1, n):  # Σ_r [<s_0 s_r>²]
        # All n bonds present, averaged over the sign of their product.
        for correlations in result[str(n)]:
            corr = in_tanh(correlations[r-1])
            M += c**n * times(corr, corr)[::2] * [mu2**k for k in range(7)] / 2
        # Only one side of the ring complete. A chain of r bonds has <s_0 s_r> = tanhʳK.
        M[r] += 1 - c**(n-r)
        M[n-r] += 1 - c**r
    # All rows of M_ij have the same sum, so Σ_ij (M⁻¹)_ij is n divided by it.
    phi = n*reciprocal(M)
    phi[0] -= n
    return phi - n*bond

def critical_point(mu2):
    """σ w_c as a series in s = 1/σ through s³."""
    square, six = ring_weight(4, mu2), ring_weight(6, mu2)
    # Copies per site: d bonds, 1 square and 2 rings of six in each plane, 16 rings of six in each cube.
    # With d = D/s the number of planes is D(D-s)/2 / s² and of cubes D(D-s)(D-2s)/6 / s³.
    s, D = np.array([0, 1, 0, 0]), np.array([Fraction(1, 2), Fraction(1, 2), 0, 0])
    planes = times(D, D - s) / 2
    cubes = times(times(D, D - s), D - 2*s) / 6
    y = np.array([Fraction(1), 0, 0, 0])  # y = w/s
    for _ in range(3):
        # 1/χ_SG = 1 - y + O(s), so adding it to y corrects one more order each time.
        inverse_chi = np.array([Fraction(1), 0, 0, 0])
        yn = np.array([Fraction(1), 0, 0, 0])
        for n in range(1, 7):
            yn = times(yn, y)
            for dimension, copies, weight in ((1, D, bond), (2, planes, square + 2*six), (3, cubes, 16*six)):
                if weight[n]:  # wⁿ / s^dimension = yⁿ s^(n - dimension)
                    power = np.eye(7, 4, dtype=int)[n - dimension]
                    inverse_chi = inverse_chi + weight[n] * times(times(copies, yn), power)
        y = y + inverse_chi
    return y

one, two = critical_point(1), critical_point(2)
series = {}
# Through s³ the only graph with a bond in tanh⁴ is the square, and it has one such bond at most.
# So σ w_c is linear in μ₂, and two values of μ₂ give both terms.
for k in (2, 3):
    series["signs", "temperature", k] = -one[k]/2       # (σ w_c)^(-1/2). There is no term in 1/σ.
    series["general", "leading", k] = 2*one[k] - two[k]
    series["general", "kurtosis", k] = two[k] - one[k]

for row in reference:
    calculated = series[row["model"], row["observable"], int(row["power"])]
    residual = calculated - Fraction(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= Fraction(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
