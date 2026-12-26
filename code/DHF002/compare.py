"""Compare with Jahromi et al., arXiv:2111.06132, Eqs. (E5)-(E8), (E10), (F4), (F6) and (F9).

The paper prints series in x = J/h. The names in reference.csv end in 2S.
  energy     ground-state energy per site. The text gives its unit as √3 h, but the constant
             term, -√3 S, shows that the unit is h.
  gamma_gap  gap at k = 0, in units of √3 h
  weight     weight of the gap mode in the difference of Sᶻ on the two sublattices, Eq. (E9)

For S = 1, 3/2 and 2 the weights in Eq. (F9) contradict Eq. (F8), the paper's own formula
for general S. At S = 1, for example, (F8) gives -0.0556 x² and (F9) has -0.00823 x².
Every term xⁿ in (F9), n > 0, carries an extra factor [2/(3√3)]ⁿ.

The paper cuts its decimals off instead of rounding them, as in 0.0277777777777 for 1/36.
The tolerance of the gap coefficients is therefore at least one unit in the last digit, not half.
"""
import csv
import json
from math import sqrt

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

# GLC gives the energies in units of h, and the weight per site, which is Eq. (E9) as written.
# With this definition the weight starts at S/3, and the paper prints 2S. The factor 6 is
# inferred from this constant, so the constants of the weight are controls. It would follow if the
# authors' operator is √6 Sᶻ, since they also take 1/6 out of the exchange in Eq. (E3).
factor = {"energy": 1, "gamma_gap": 1/sqrt(3), "weight": 6}

rescaled = 0
for row in reference:
    n, quantity = int(row["power"]), row["observable"]
    calculated = factor[quantity] * result[row["model"]][quantity][n]
    residual = calculated - float(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")
    if quantity == "weight" and row["status"] == "mismatch":
        rescaled += (abs(calculated*(2/(3*sqrt(3)))**n - float(row["source"]))
                     <= float(row["tolerance"]))

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
print(rescaled, "of the weights that disagree would agree without the factor [2/(3√3)]^n in Eq. (F9)")
