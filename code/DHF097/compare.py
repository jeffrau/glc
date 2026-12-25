"""Compare with Zheng, Hamer, Singh, Trebst and Monien, Phys. Rev. B 63, 144411 (2001).

Coefficients of λⁿ in energies divided by J(1 + δ).
  alternating  Table I, y = 0 at k = π/2. Bound states S1, S2 (singlets), T1, T2 (triplets),
               antibound states Q1, Q2 (quintets), lower and upper continuum edge Cl, Cu.
  chain_bound  Eq. (11). "T1_cos2" is the coefficient of cos(2·2k) in E_T1(k).
  disorder     Table II, y = 1/2. The ending _0 means k = 0 and _half means k = π/2.
Two free triplets of total momentum K have the energy ω(k) + ω(K - k). For small λ its extrema
over k are ω(0) + ω(π/2) (lower) and 2ω(π/4) (upper) for y = 0 and K = π/2, and for y = 1/2 the
minima are 2ω(0) at K = 0 and 2ω(π/4) at K = π/2.

The tables go to λ¹¹ and λ¹⁹ (λ⁷ for S1 and S2 in Table I). Table I and the bound states of
Table II are compared to λ⁹, and column Cl of Table II to λ¹⁹. S3 in Table II is not compared.
Five coefficients of Cl in Table II, from λ¹⁶ on, differ by up to 4e-9, more than their last
printed digit. GLC's values are computed in quadruple precision, so its rounding is not the cause.
"""
import csv
import json
from fractions import Fraction
import numpy as np

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

# Continuum edges from the one-triplet energy ω at k = 0, π/4 and π/2.
w0, w1, w2 = np.array(result["alternating"]["triplet"])
edges = {"alternating": {"Cl": w0 + w2, "Cu": 2*w1}}
w0, w1, w2 = np.array(result["disorder"]["triplet"])
edges["disorder"] = {"Cl_0": 2*w0, "Cl_half": 2*w1}

# Fit E(k) = Σ_j c_j cos(2jk) at each order n, where j goes up to n.
points = result["dispersion"]
cosines = np.array([[np.cos(j*p["2k"]) for j in range(4)] for p in points])

for row in reference:
    name, n = row["observable"], int(row["power"])
    if row["model"] == "chain_bound":  # for example T1_cos2
        energies = [p[name[0]][n] for p in points]
        calculated = np.linalg.lstsq(cosines[:, :n+1], energies)[0][int(name[-1])]
    elif name[0] == "C":
        calculated = edges[row["model"]][name][n]
    else:
        state = name if row["model"] == "disorder" else name + "_half"
        calculated = result[row["model"]][state][n]

    calculated = float(calculated)
    residual = calculated - float(Fraction(row["source"]))
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
