"""Compare with Hamer, Zheng and Singh, Phys. Rev. B 68, 214408 (2003), Tables I-III.

The paper uses S⁻⁺ = S^xx + S^yy = 2 S^zz and counts per dimer. GLC gives S^zz per spin, so
every weight is multiplied by 4. S is the total, S1 the one-triplet part, S2 the
two-triplet part.
  S harmonic n, S1 harmonic n   a_n in S(k) = Σ_n a_n cos(n kd/2), Tables I and II
  S_pi, S_2pi, ...              values at kd = π and 2π
  T1_pi, T2_pi, S2pc_pi         bound states and the two-triplet continuum at kd = π
  Phi1, Phi2                    average of S1 and S2 over k
  R, R1, R2                     limit of S/k², S1/k² and S2/k² for k → 0, with d = 1
  W2                            average over k of S2(k)/S(k)
"""
import csv
import json
import numpy as np

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

theta = np.pi*np.array(result["momenta"])[:60, 0]  # kd/2

def ratio(a, b):
    """Power series a/b at every momentum."""
    c = np.zeros_like(a)
    for n in range(a.shape[1]):
        c[:, n] = (a[:, n] - sum(c[:, n-j]*b[:, j] for j in range(1, n+1))) / b[:, 0]
    return c

series, S = {}, {}
for name in ["S", "S1", "S2"]:
    values = 4*np.array(result[name])
    S[name] = values[:60]
    series[name + "_pi"], series[name + "_2pi"] = values[60:]
    a = [(2 if n else 1) * np.cos(n*theta) @ S[name] / 60 for n in range(28)]
    for n in range(28):
        series[f"{name} harmonic {n}"] = a[n]
    # cos(n kd/2) = 1 - n²k²/8 + ...
    series["R" + name[1:]] = -sum(n**2 * a[n] for n in range(28)) / 8
    series["Phi" + name[1:]] = a[0]
series["W2"] = ratio(S["S2"], S["S"]).mean(axis=0)
for name in ["T1", "T2"]:
    series[name + "_pi"] = 4*np.array(result[name])
series["S2pc_pi"] = series["S2_pi"] - series["T1_pi"][:14] - series["T2_pi"][:14]

for row in reference:
    calculated = series[row["observable"]][int(row["power"])]
    residual = calculated - float(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")

# The column headed W_2p starts at 1, although two triplets have no weight at λ = 0.
W1 = ratio(S["S1"], S["S"]).mean(axis=0)
same = [abs(W1[int(row["power"])] - float(row["source"])) <= float(row["tolerance"])
        for row in reference if row["observable"] == "W2"]
print(sum(same), "of", len(same), "values in the column W_2p equal the average of S1/S instead")
