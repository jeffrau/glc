"""Compare with Vidal, Schmidt and Dusuel, arXiv:0809.1553, at Jz = 1/2.

  energy    ground-state energy per dimer, Eqs. (43), (48), (50), (51) and (C2)
  Czz, Cxx  correlations on z and x links, Eqs. (57)-(60) and Appendix E
  mu, D1-D4 local energy and hopping of the excitation on a chain, Eq. (D2) and Appendix D
  I0z, I2z  weights of the states with no and two fermions after one σᶻ, Eqs. (63) and (64)
  P         probability to stay free of fermions after a string of m σᶻ, Eq. (65)
  A, B      P = exp(A - m B), Eqs. (66) and (67)
"pure" is the coefficient of Jxⁿ + Jyⁿ, "mixed" of Jx²Jy² or Jx⁴Jy² + Jx²Jy⁴. "chain" has Jy = 0.
"""
import csv
import json
from fractions import Fraction
import numpy as np

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

series = {}
n = np.arange(11)

# The energy is half the sum of the negative levels. Remove the shift of 4 by the field.
for model in ["free", "full", "rows", "bands"]:
    level = np.mean(result[model], axis=0)
    level[0] -= 4
    series[model, "energy"] = level/2
chain = result["chain"]
series["chain", "energy"] = np.array([Fraction(c) for c in chain["energy"]])

# Correlations follow from C_α = -∂e/∂J_α, Eq. (56). The energy is homogeneous of degree
# one in the couplings, e = Σ_n e_n (2Jz)¹⁻ⁿ λⁿ. In 2D, λ stands for both Jx and Jy.
for model, links in [("free", 2), ("full", 2), ("chain", 1)]:
    e = series[model, "energy"]
    series[model, "Czz"] = 2*(n - 1)*e
    series[model, "Cxx"] = -(n*e)[1:]/links

# The paper writes the hopping amplitudes with a minus sign, Eq. (D1).
hopping = {int(r): [Fraction(c) for c in values] for r, values in chain["hopping"].items()}
series["chain", "mu"] = hopping[0]
for r in range(1, 5):
    series["chain", f"D{r}"] = [-c for c in hopping[r]]

def log_probability(before, after):
    """log P through order six, from P⁴ = det(1 - D²), where D is the change of the projector."""
    def multiply(a, b):
        return [sum(a[j] @ b[k-j] for j in range(k+1)) for k in range(7)]
    D = np.subtract(after, before)
    D = [*D, 0*D[0]]  # D starts at order one, so its sixth order does not enter D².
    D2 = multiply(D, D)
    D4 = multiply(D2, D2)
    D6 = multiply(D4, D2)
    return np.array([-np.trace(D2[k] + D4[k]/2 + D6[k]/3)/4 for k in range(7)])

def exponential(a):
    """Power series of exp(a), for a[0] = 0."""
    p = [1.0]
    for k in range(1, len(a)):
        p.append(sum(j*a[j]*p[k-j] for j in range(1, k+1))/k)
    return np.array(p)

def separate(chain, both):
    """Pure and mixed coefficients from the series at Jy = 0 and at Jy = Jx."""
    mixed = both - 2*chain
    mixed[6] /= 2  # Jx⁴Jy² and Jx²Jy⁴
    return {"pure": chain, "mixed": mixed}

log_P = {(m, Jy): log_probability(result[f"string 0, Jy {Jy}"], result[f"string {m}, Jy {Jy}"])
         for m in range(1, 5) for Jy in [0, 1]}
for m in range(1, 5):
    P = separate(exponential(log_P[m, 0]), exponential(log_P[m, 1]))
    for part in P:
        series[f"string {m}", f"P {part}"] = P[part]
# Two lengths fix A and B. The others test that log P is linear in m.
A = separate(*[2*log_P[1, Jy] - log_P[2, Jy] for Jy in [0, 1]])
B = separate(*[log_P[1, Jy] - log_P[2, Jy] for Jy in [0, 1]])
for part in ["pure", "mixed"]:
    series["string", f"A {part}"] = A[part]
    series["string", f"B {part}"] = B[part]
# One σᶻ is a string of length one. It creates at most two fermions, so I0z + I2z = 1.
series["chain", "I0z"] = series["string 1", "P pure"]
series["chain", "I2z"] = -series["string 1", "P pure"]

for row in reference:
    calculated = series[row["model"], row["observable"]][int(row["power"])]
    residual = calculated - Fraction(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
