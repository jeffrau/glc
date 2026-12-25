"""Compare with Hida, J. Phys. Soc. Jpn. 61, 1013 (1992), Table I.

The table lists the coefficients of (J/J')ⁿ, with J' = 1, in three quantities:
  chi  staggered susceptibility χ = -∂²E/∂h², Eq. (2.3), per dimer
  S    S_π = Σ_j σ_ij <S_i·S_j>, Eq. (2.4)
  xi   ξ² = Σ_j σ_ij r_ij² <S_i·S_j> / S_π, Eq. (2.5)
Here i and j lie in the same layer, σ_ij = (-1)^(x_i - x_j + y_i - y_j) and r_ij is their distance.
Eq. (2.3) does not say what E is counted per. Orders 1 to 6 of χ are the values per dimer.
At J = 0 a dimer has χ = 2, because the staggered field joins its singlet to one triplet state
with matrix element 1 across a gap of 1. The table has 0.0 there. Gelfand, Phys. Rev. B 53,
11309 (1996), calls it a misprint.
"""
import csv
import json

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

series = {
    "chi": result["chi"],
    # GLC gives the zz part of <S_i·S_j>, which is one third of it.
    "S": [3*c for c in result["S"]],
    # GLC gives -∂²S(q)/∂q² / 2S(q), averaged over the x and y directions. That is ¼ of the
    # mean of r² = x² + y².
    "xi": [4*c for c in result["xi2"]],
}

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
