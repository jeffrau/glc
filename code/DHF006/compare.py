"""Compare with Oitmaa, Singh and Zheng, cond-mat/9602055, Tables I-IV and Eq. (14).

Tables I and II   coefficients of xⁿ, with J∥ = 1. M is the order parameter: the staggered
                  magnetization for y = 1 and the collinear one for y = -1.
Strong rungs      coefficients of (1/y)ⁿ, with J⊥ = 1. Table III lists a_{n,m} in the triplet
                  energy ε(kx, π)/J⊥ = Σ a_{n,m} (1/y)ⁿ cos(m kx).
Table IV          coefficients of βⁿ, y = 1. The reference values are the printed integers c_i
                  with the factors in the caption,
                      χ = β Σ c_i βⁱ/(n_l 2^(i+4) i!),   C = β² Σ c_i βⁱ/(n_l 2^(i+5) i!).

All heat capacities differ from the paper by the factor 2(i+1). They agree if the caption reads
C = β² Σ c_i βⁱ/(n_l 2^(i+6) (i+1)!). The first term shows that the printed factor is wrong.
It must be β² times the variance of the energy per site at infinite temperature, 3/16 for each
bond. Two legs have 3/2 bonds per site, which gives 9/32. The caption gives 9/16.
"""
import csv
import json

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv", encoding="utf-8") as f:
    reference = list(csv.DictReader(f))

names = {"Table I · Ground-state energy per site": "energy",
         "Table I · Staggered magnetization M": "M",
         "Table I · Longitudinal susceptibility χ∥": "chi_parallel",
         "Table II · Transverse susceptibility χ⊥": "chi_perp",
         "Table IV · Uniform susceptibility χ": "chi",
         "Table IV · Heat capacity C/kᵦ": "C",
         "Eq. (14) · Strong-rung ground-state energy": "energy"}
harmonics = ["On-site", "cos k"] + [f"cos({m}k)" for m in range(2, 9)]

for row in reference:
    series, n = result[row["model"]], int(row["power"])
    if row["observable"] in names:
        calculated = series[names[row["observable"]]][n]
    else:
        m = harmonics.index(row["observable"])
        # The triplet moves by m rungs to the left or to the right.
        calculated = (2 if m else 1)*series["hopping"][m][n]
    residual = calculated - float(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
