"""Compare with Kim and Joseph, J. Phys. A 8, 891 (1975).

Eq. (7) gives ln Z per site in powers of u = exp(K) - 1 for any field,
    ln g_1 + (z/2) G_2 u + [(z/2)(z-1) G_3 - (z/2)(z-1/2) G_2²] u² + ...,
with z neighbours. reference.csv has its value for exp(ζ_1) = 2 and the other fields zero, where
G_n = (2ⁿ + q - 1)/(q + 1)ⁿ.

The other series are in v = (exp(K) - 1)/(exp(K) + q - 1). With m = (q<n_1> - 1)/(q-1),
    Appendix A.1:  q χ = q ∂m/∂ζ_1                       (linear),
    Appendix A.2:  q² χ_3/(q-2) = q²/(q-2) ∂²m/∂ζ_1²     (quadratic).
Appendix A.3 has τ/m = Σ_n vⁿ ψ_n(m) for q = 3 on the fcc lattice, where
τ = (exp(ζ_1) - 1)/(exp(ζ_1) + q - 1). It is the inverse of m = φ_1 τ + φ_2 τ² + ..., so that
    τ/m = 1/φ_1  -  (φ_2/φ_1³) m  + ...                  (constant and slope).
By Eqs. (16) and (17), φ_1 = q χ and 2φ_2 = q² χ_3 - (q-2) φ_1.
"""
import csv
import json
from fractions import Fraction
import numpy as np

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

def in_v(series, q):
    """Substitute K = ln(1 + (q-1)v) - ln(1 - v) in a series in K."""
    size = len(series)
    K = [0] + [(1 - (1-q)**n)/n for n in range(1, size)]
    total, power = np.zeros(size), np.eye(size)[0]
    for c in series:
        total += c*power
        power = np.convolve(power, K)[:size]
    return total

series = {}
for name, values in result.items():
    if name.endswith("field"):
        a = values
        series[name, "logz"] = [a[0], a[1], a[2] - a[1]/2]  # K = u - u²/2 + ...
        continue
    q = int(name[-1])
    # <n_1> is the first derivative of ln Z, so m brings a factor q/(q-1).
    second, third = values
    linear = in_v(second, q) * q**2/(q-1)
    quadratic = in_v(third, q) * q**3/((q-1)*(q-2))
    series[name, "linear"] = linear
    series[name, "quadratic"] = quadratic
    if name == "fcc3":
        phi1 = linear
        phi2 = (q-2)*(quadratic - linear[:len(quadratic)])/2
        inverse = [1/phi1[0]]  # 1/φ_1
        for n in range(1, len(phi1)):
            inverse.append(-np.dot(phi1[1:n+1], inverse[::-1])/phi1[0])
        slope = -phi2
        for _ in range(3):
            slope = np.convolve(slope, inverse)[:len(phi2)]
        series[name, "constant"] = inverse
        series[name, "slope"] = slope

for row in reference:
    calculated = float(series[row["model"], row["observable"]][int(row["power"])])
    residual = calculated - float(Fraction(row["source"]))
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
