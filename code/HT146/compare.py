"""Compare with Tucker, J. Phys. C 11, 3281 (1978), p. 3287 and the Appendix.

  geometry  Second moment divided by 2X², with X = S(S+1)/3 = <Sᶻ Sᶻ>. The paper prints
                6 + 12G² - 2Σ_x - 4G²Σ_xy  (sc),   12 + 6G² - 4Σ_xy - 2G²Σ_2x  (fcc)
            as proportional to the moment. The factor 2X² is from Eq. (5) of Tucker,
            J. Phys. C 11, 521 (1978).
  fourth    Fourth moment. The Appendix has the lattice sums over R and A in
                2X³ Σ {J(R)² J(A)² [7 - 10 exp(ik·R) + 3 exp(ik·(R-A))]
                       + J(R)² J(A) J(R-A) [-2 - 2 exp(ik·R) + 4 exp(ik·A)]}
                - X² (8X+1) Σ J(R)⁴ [1 - exp(ik·R)],
            which is Eq. (6) of the same 1978 paper without dilution.
Σ_x = cos k_x a + cos k_y a + cos k_z a, Σ_xy = cos k_x a cos k_y a + ... and Σ_2x = cos 2k_x a + ...
a is the edge of the cube on the sc lattice and half the edge on the fcc lattice.

reference.csv has the values for J = 1. The model "fcc,0.4,0.25" is G = 0.4 and h = 0.25.
"""
import csv
import json

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

for row in reference:
    M = result[row["model"]]
    if row["observable"] == "geometry":
        calculated = M["M2"] / (2*M["M0"]**2)  # M0 = X
    else:
        calculated = M["M4"]

    residual = calculated - float(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
