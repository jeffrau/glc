"""Compare with Houghton, Khurana and Seco, Phys. Rev. B 34, 1700 (1986), through (βJ̃)².

The paper prints diagrams, with averages over the random field of the cumulants M_n of one
spin. With m = tanh(βh), M₁ = m, M₂ = 1 - m², M₃ = -2m(1 - m²) and M₄ = -2(1 - m²)(1 - 3m²).
From Eq. (B1) and Fig. 2, with x = βJ̃ and z = 2d,
    k_B T χ = [M₂] + [M₂]² x + {[M₂]³ + D/(2z)} x² + ...,
    D = [M₄][M₂] + [M₄][M₁²] + 2[M₃M₁][M₂] + 2([M₂²] - [M₂]²)[M₂].
reference.csv has these three coefficients evaluated for two laws of the field, Eq. (1.2),
    gaussian  βh normally distributed with standard deviation βσ,
    binary    βh = ±βH with equal probability,
for βσ or βH = 0.3 and 0.6. For example gaussian3d4 means βσ = 0.3 and d = 4. The dimensions
are those of Fig. 3, where d = 150 stands for mean-field theory.
"""
import csv
import json
from math import prod
import numpy as np

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

chi = {}
for law in ("gaussian", "binary"):
    for tenths in (3, 6):
        if law == "gaussian":  # Gauss-Hermite integration
            x, weights = np.polynomial.hermite_e.hermegauss(160)
            weights /= np.sqrt(2*np.pi)
        else:
            x, weights = np.array([1]), np.array([1])
        m = np.tanh(tenths/10 * x)

        # Through second order no spin has more than four factors S, two from χ and two from its
        # bonds. So the average is linear in [m²] and [m⁴] of each spin. Any weights on m = 0,
        # ±1/3 and ±1/2 with the same moments give the same result, even if some are negative.
        moments = [weights @ m**k for k in (0, 2, 4)]
        w0, w3, w2 = np.linalg.solve([[1, 1, 1], [0, 1/3**2, 1/2**2], [0, 1/3**4, 1/2**4]], moments)
        weight = {(1, 1): w0, (2, 1): w3/2, (1, 2): w3/2, (3, 1): w2/2, (1, 3): w2/2}

        average = {2: np.zeros(3), 3: np.zeros(3)}
        for states, series in result:
            average[len(states)] += prod(weight[tuple(s)] for s in states) * np.array(series)
        bond, chain = average[2], average[3]

        # Each spin has z/2 bonds and z(z-1)/2 chains of two bonds. The coupling of a bond is J̃/z.
        for d in (3, 4, 5, 6, 150):
            z = 2*d
            chi[f"{law}{tenths}d{d}"] = [
                bond[0]/2,
                z/2 * bond[1]/z,
                z/2 * bond[2]/z**2 + z*(z-1)/2 * (chain[2] - 2*bond[2])/z**2]

for row in reference:
    calculated = float(chi[row["model"]][int(row["power"])])
    residual = calculated - float(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
