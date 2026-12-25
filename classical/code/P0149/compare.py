"""Compare with Joyce and Bowers, Proc. Phys. Soc. 89, 776 (1966).

The susceptibility is written (3kT/m²) χ = 1 + Σ (a_n/2ⁿ) Kⁿ and a_9 is given for sc and bcc.
Table 1 lists the coefficients of Kⁿ in the heat capacity C/k.
"""
import csv
import json
from fractions import Fraction

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

series = {}
for lattice in ("sc_heis", "bcc_heis", "fcc_heis"):
    # χ from one spin component is m²/3kT at high temperature.
    chi = [Fraction(c) for c in result[lattice]["T chi"]]
    series[lattice, "chi"] = [3 * 2**n * c for n, c in enumerate(chi)]
    # C/k = K² d²(log Z)/dK².
    log_Z = [Fraction(c) for c in result[lattice]["log Z"]]
    series[lattice, "cv"] = [n*(n-1)*c for n, c in enumerate(log_Z)]

for row in reference:
    calculated = series[row["model"], row["observable"]][int(row["power"])]
    residual = calculated - Fraction(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= Fraction(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
