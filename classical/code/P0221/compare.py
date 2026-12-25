"""Compare with Ferer, Moore and Wortis, Phys. Rev. B 4, 3954 (1971), Table I.

The columns, in powers of v and with names from reference.csv, are
    chi   χ = Σ_r Γ(r) at h = 0,
    mu    μ₂ = Σ_r r² Γ(r) at h = 0,
    cv    C/(18k) per spin at h = 0,
    chih  the coefficient of h² in Σ_r Γ(r),
    muh   the coefficient of h² in Σ_r r² Γ(r).
The table heads the last two columns 2μ₀₂ and 2μ₂₂, and Eq. (1.7) defines μ₀₂ and μ₂₂ as second
derivatives in h. The numbers are half of those derivatives. A free spin shows it:
Γ(0) = 1/3 - h²/15 + ..., and the column starts at -0.0667.
Distances are in units of the nearest-neighbour distance. The paper does not say so, but
the first term of μ₂ is 12 r² v/9 = 4v/3 for the 12 neighbours.
"""
import csv
import json
from fractions import Fraction
import numpy as np

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

# Σ_r Γ(r) = Tχ is the second derivative of log Z in h, so its h² coefficient is half the fourth.
series = {
    "chi": [Fraction(c) for c in result["T chi"]],
    "chih": [Fraction(c)/2 for c in result["d4 log Z"]],
    "cv": [Fraction(c)/18 for c in result["C"]],
}

# Second moment at each field, in powers of 1/T.
fields = [float(mH) for mH in result["correlations"]]
moments = []
for pairs in result["correlations"].values():
    moments.append(sum((x*x + y*y + z*z)/2 * np.array(terms) for x, y, z, terms in pairs))
series["mu"] = moments[fields.index(0)]

# At order k the moment is a polynomial in (mH)² of degree k/2 or less.
# The linear term belongs to vᵏ⁻² h².
series["muh"] = []
for k in range(2, 7):
    values = [moment[k] for moment in moments]
    series["muh"].append(np.polynomial.polynomial.polyfit(np.square(fields), values, k//2)[1])

for row in reference:
    calculated = series[row["observable"]][int(row["power"])]
    residual = calculated - Fraction(row["source"])
    row.update(actual=calculated, residual=float(residual),
               status="match" if abs(residual) <= Fraction(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
