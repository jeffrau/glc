"""Compare with Wentworth and Wang, J. Appl. Phys. 73, 5485 (1993), Fig. 1.

The figure shows the ratios r_n = e_n/e_(n-1) for the staggered susceptibility per site,
    kTχ_s = Σ_n e_n(y) Kⁿ,  K = β|J|,
at fixed effective field y = β(h - 8|J|M) = 0.1, 0.4, 0.7 and 0.9. The paper's χ_s is twice as
large, one value for each pair of sites, which drops out of the ratios. GLC gives kTχ_s and M in
powers of K at fixed t = tanh(βh), where βh = y + 8KM. The column x in reference.csv is the abscissa
1/n of the figure.
"""
import csv
import json
import numpy as np

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

# The coefficient of Kⁿ is a polynomial in t. Each term holds 2n spins from the bonds, plus two in
# kTχ_s or one in M, which limits its degree. For n > 0 it vanishes at saturation, t = ±1. So it is
# (1 - t²) p_n(t²) in kTχ_s, with p_n of degree n, and t (1 - t²) q_n(t²) in M, with q_n of degree
# n-1. For n = 0 the two are 1 - t² and t. The five values of t determine p_0 to p_4 and q_1 to q_3.
t = np.array([run["t"] for run in result])
chi = np.array([run["T chi"] for run in result])
M = np.array([run["M"] for run in result])
p = [np.polyfit(t**2, chi[:, n]/(1 - t**2), n) for n in range(5)]
up = t > 0  # M = 0 at t = 0 says nothing about q_n.
q = [[0]] + [np.polyfit(t[up]**2, M[up, n]/(t*(1 - t**2))[up], n-1) for n in (1, 2, 3)]

# From here on, a power series in K is an array with the coefficients of K⁰ to K⁴.
one = np.array([1, 0, 0, 0, 0])

def times(a, b):
    return np.convolve(a, b)[:5]

def tanh(H):
    """T = tanh(H), from dT/dK = (1 - T²) dH/dK."""
    T = np.tanh(H[0])*one
    for n in (1, 2, 3, 4):
        slope = one - times(T, T)
        T[n] = sum(j*H[j]*slope[n-j] for j in range(1, n+1))/n
    return T

def total(polynomials, x):
    """Σ_n Kⁿ p_n(x), where x is a power series too."""
    result = 0*one
    for n, polynomial in enumerate(polynomials):
        value = 0*one
        for c in polynomial:
            value = times(value, x) + c*one
        result = result + np.append(np.zeros(n), value)[:5]
    return result

e = {}
for name, y in [("field0", 0.1), ("field1", 0.4), ("field2", 0.7), ("field3", 0.9)]:
    H = y*one  # βh. Each pass through βh = y + 8KM makes it right to one more power of K.
    for _ in range(4):
        T = tanh(H)
        M_y = T + times(times(T, one - times(T, T)), total(q, times(T, T)))
        H = np.append(y, 8*M_y)[:5]
    T = tanh(H)
    e[name] = times(one - times(T, T), total(p, times(T, T)))

for row in reference:
    n = round(1/float(row["x"]))
    calculated = e[row["observable"]][n]/e[row["observable"]][n-1]
    residual = calculated - float(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
