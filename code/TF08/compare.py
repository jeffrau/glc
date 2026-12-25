"""Compare with Elliott and Wood, J. Phys. C 4, 2359 (1971), Table 1.

`model` is d,u with d = 2 for the square and 3 for the simple cubic lattice, and u = βΓ/2.
`power` is n of the coefficient a_n in Eq. (14), χ_zz = β Σ_n a_n (βJ)ⁿ per spin.

The numbers in the table do not have the normalization of Eqs. (1) and (14), and the paper does
not say so. It is inferred from the table itself. At Γ = 0 the simple cubic column is
½(1, 6, 30, 148, ...). That is the zero-field Ising series, with half the susceptibility of
σᶻ = 2Sᶻ and with J/4 in place of J. In the same units independent spins have a₀ = tanh(u)/2u,
which is the printed a₀ at every u except 5. There it is 0.09999, and the table has 0.09991 and
0.0999. The calculated values are converted to these units.
"""
import csv
import json
import numpy as np
from numpy.polynomial import Chebyshev, Polynomial

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

series = {}
for model, chi in result["chi"].items():
    # Half the susceptibility of σᶻ, and the polynomial through all the points.
    fit = Chebyshev.fit(result["J/4"], np.array(chi)/2, len(chi) - 1)
    series[model] = fit.convert(kind=Polynomial).coef

for row in reference:
    calculated = series[row["model"]][int(row["power"])]
    residual = calculated - float(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
