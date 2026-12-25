"""Compare with Gelfand et al., cond-mat/9603025, Table I.

The table lists the coefficients c_n of λⁿ in the triplet energy, Eq. (3),
    Δ(q)/J1 = 1 + λ² c_2(0,0) + ½ (cos qx + cos qy) [λ c_1(1,0) + λ² c_2(1,0)]
                + λ² cos qx cos qy c_2(1,1) + ½ λ² (cos 2qx + cos 2qy) c_2(2,0),
at J2/J1 = γ = 0, 0.4 and 0.5. Each c_n is a Fourier coefficient of Δ(q), found here
by averaging over a grid of momenta.
"""
import csv
import json
import numpy as np

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

qx, qy = 2*np.pi*np.array(result["momenta"]).T
# The mean of cos² is 1/2, which fixes the factors in front.
waves = {
    "c(0,0)": 1 + 0*qx,
    "c(1,0)": 2*(np.cos(qx) + np.cos(qy)),
    "c(1,1)": 4*np.cos(qx)*np.cos(qy),
    "c(2,0)": 2*(np.cos(2*qx) + np.cos(2*qy)),
}

for row in reference:
    energy = np.array(result[row["model"]])[:, int(row["power"])]
    calculated = np.mean(waves[row["observable"]]*energy)
    residual = calculated - float(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
