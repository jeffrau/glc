"""Compare with Brehmer et al., Phys. Rev. B 60, 329 (1999), Eq. (4).

The paper prints the triplet energy as ω(k) = t0 + t1 cos k + t2 cos 2k + t3 cos 3k in units
of the rung coupling, through third order in J_leg and J_ring. The reference values are the
coefficients of J_legᵃ J_ringᵇ ("leg a ring b") in each t after multiplying out the brackets.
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
for k in range(4):
    # Amplitude to move by k rungs, one row for each pair of couplings, zero if GLC lists none.
    # The amplitudes for k and -k are equal and make one cosine.
    amplitude = np.array([dict(run["hopping"]).get(k, [0]*4) for run in result]) * (2 if k else 1)
    for n in range(4):
        # At order n the amplitude is Σ_j c_j J_leg^(n-j) J_ring^j.
        monomials = [[run["leg"]**(n - j) * run["ring"]**j for j in range(n + 1)] for run in result]
        c = np.linalg.lstsq(monomials, amplitude[:, n])[0]
        for j in range(n + 1):
            series[f"cos {k}", f"leg{n-j} ring{j}"] = c[j]

for row in reference:
    calculated = series[row["model"], row["observable"]]
    residual = calculated - float(Fraction(row["source"]))
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
