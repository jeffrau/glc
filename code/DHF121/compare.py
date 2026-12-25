"""Compare with Müller, Vekua and Mikeska, Phys. Rev. B 66, 134423 (2002), Eq. (7).

The paper prints the triplet energy as ω(q)/J_rung = μ0 + μ1 cos q + μ2 cos 2q + μ3 cos 3q,
through third order in α_L = J_leg/J_rung and α_R = J_ring/J_rung. The reference values are
the coefficients of α_Lᵃ α_Rᵇ ("leg a ring b") in each μ after multiplying out the brackets.

The paper prints μ0 = 1 - 2α_R + (3/8)(α_L - α_R)²(2 + α_R + 5α_L). GLC gives 2 + α_L + 5α_R in
the last factor, as does Eq. (4) of the earlier paper by two of the authors, Phys. Rev. B 60,
329 (1999). The four cubic terms of μ0 therefore disagree.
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
        # At order n the amplitude is Σ_j c_j α_L^(n-j) α_R^j.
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
