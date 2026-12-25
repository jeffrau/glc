"""Compare with Pfeuty and Elliott, J. Phys. C 4, 2370 (1971), for d = 1, 2 and 3.

  2M       coefficients of xⁿ in 2<Sᶻ>, Eq. (3.3)
  4G       coefficients of yⁿ in 4G, Eq. (4.3)
  omega_m  coefficients of yⁿ in ω(k)/Γ, Eq. (4.14), at the momenta k = (2π/6)(m, m, ...)
           where γ(k) = 1, 1/2, -1/2 and -1
The paper gives each coefficient as a function of the coordination number q, evaluated in
reference.csv at q = 2, 4 and 6. The y² term of Eq. (4.14) is printed with 2/9. It must be
2/q, as in Eqs. (4.11) and (4.18), and that value is used.
"""
import csv
import json
from fractions import Fraction

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

for row in reference:
    series, observable, n = result[row["model"]], row["observable"], int(row["power"])
    if observable == "2M":
        calculated = 2*series["M"][n]
    elif observable == "4G":
        calculated = 4*series["G"][n]
    else:
        m = int(observable.split("_")[1])
        calculated = series["omega"][m][n]
    residual = calculated - float(Fraction(row["source"]))
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
