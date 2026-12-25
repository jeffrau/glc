"""Compare with Oitmaa and Hamer, Phys. Rev. B 83, 094437 (2011), Tables I and III.

The tables list, per site and in powers of K = βJ, for the square and simple cubic lattices
    logZ      log Z
    response  χ/(βJ²), the response to a field h in H - hD, Eq. (5)
    Q         <D²> - <D>², Eq. (9)
"response_eq11" is Eq. (11) for χ/β at Jx = Jy = 1 and K⁸. Table I has a different number there,
equal to its own entry at K¹².
"""
import csv
import json
from fractions import Fraction

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

series = {}
for lattice, d in [("square", 2), ("cubic", 3)]:
    log_Z, chi_x = result[lattice]["logZ"], result[lattice]["chi_x"]
    # All d bond directions are equivalent, so the responses of the bond energies E_α are one
    # diagonal χ_xx and one off-diagonal χ_xy. For D = E_x - E_y or 2 E_z - E_x - E_y,
    #     χ_D = d(d - 1)(χ_xx - χ_xy),    χ_H = d χ_xx + d(d - 1) χ_xy,
    # and so χ_D = d² χ_xx - χ_H. The response of H itself is χ_H = β ∂²(log Z)/∂β².
    response = [d**2 * chi_x[n+1] - (n+2)*(n+1)*log_Z[n+2] for n in range(len(log_Z) - 2)]
    series[lattice] = {"logZ": log_Z, "Q": result[lattice]["Q"],
                       "response": response, "response_eq11": response}

for row in reference:
    calculated = series[row["model"]][row["observable"]][int(row["power"])]
    residual = calculated - float(Fraction(row["source"]))
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
