"""Compare with Brankov, Przystawa and Praveczki, J. Phys. C 5, 3387 (1972).

Eqs. (7) and (8) expand kT χ/(μ² σ_2) = Σ_n a_n yⁿ in y = 2z σ_2 J/kT, where z is the number of
neighbours and σ_n = <(Sᶻ)ⁿ>/Sⁿ for one spin without exchange.
Table 2 prints a_n to four decimals for S = 1 and D = 0 ("one") and for D → ∞ ("doublet").
Eqs. (9)–(13) with Table 1 give a_n as polynomials in σ_2, σ_4 and σ_6. reference.csv holds
their values for S = 3/2 ("half") and S = 2 ("two") at D = 0, and for S = 1 with
exp(-D/kT) = 2 ("finiteone").
"""
import csv
import json
from fractions import Fraction

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

neighbours = {"sc": 6, "bcc": 8, "fcc": 12}
series = {}
for lattice, z in neighbours.items():
    for name in ("doublet", "one", "half", "two", "finiteone"):
        # Σ_j <Sᶻ_0 Sᶻ_j> in powers of J/(S² kT). S drops out of σ_2 J = <(Sᶻ)²> J/S².
        chi = [Fraction(c) for c in result[lattice + name]]
        s2 = chi[0]  # <(Sᶻ)²>
        series[lattice + name] = [c / s2 / (2*z*s2)**n for n, c in enumerate(chi)]

for row in reference:
    calculated = series[row["model"]][int(row["power"])]
    residual = calculated - Fraction(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= Fraction(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
