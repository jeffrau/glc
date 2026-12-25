"""Compare with Mikeska and Müller, Appl. Phys. A 74 (Suppl.), S580 (2002), Eq. (1).

The minimum of the triplet energy ω(q) lies at 0 < q < π for J1d < J1 < J1u. The paper prints
both limits in powers of J2 through J2⁵, with J = 1.

GLC gives hopping amplitudes t_r over r dimers, with ω(q) = Σ_r t_r cos(qr). A minimum leaves
q = 0 or q = π when the curvature there vanishes,
    upper  J1u  Σ_r r² t_r = 0         (q = 0)
    lower  J1d  Σ_r (-1)^r r² t_r = 0  (q = π).
With J2 = y and J1 = ρ y, order n of the sum is yⁿ P_n(ρ), where P_n has degree n. The zero is
found as a series ρ = ρ_0 + ρ_1 y + ..., so that J1 = ρ_0 y + ρ_1 y² + ... The limits through
J2⁵ need only the first five orders.

GLC gives -3/4 for the last term of J1u, which is printed as +3/4.
"""
import csv
import json
import numpy as np
from numpy.polynomial import Polynomial

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

ratios = [float(ratio) for ratio in result]
y = Polynomial([0, 1])
boundary = {}
for name, sign in [("upper", 1), ("lower", -1)]:
    sums = np.array([sum(sign**abs(r) * r**2 * np.array(t) for r, t in hopping)
                     for hopping in result.values()])
    P = [Polynomial.fit(ratios, sums[:, n], n).convert() for n in range(1, 6)]

    # ρ_k first appears at order y^(k+1), through P_1 alone, which is linear in ρ.
    rho = np.zeros(5)
    for k in range(5):
        rest = sum(P[n](Polynomial(rho)) * y**n for n in range(k + 1))
        rho[k] = -rest.coef[k] / P[0].coef[1]
    boundary[name] = rho

for row in reference:
    calculated = boundary[row["observable"]][int(row["power"]) - 1]
    residual = calculated - float(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
