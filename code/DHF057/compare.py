"""Compare with Cabra, Honecker and Pujol, Phys. Rev. B 58, 6241 (1998).

Coefficients of (J/J')^power Δ^m in units of J', with m in the name of the observable:
  rung_xxz  two legs. Gap to the states with Sᶻ = ±1, Eq. (4.1)
  open3     three legs, open rungs. Ends hc1 and hc2 of the plateau at 1/3 of the full
            magnetization, Eqs. (4.3) and (4.4)
  tube4     four legs, periodic rungs. Gap, and ends of the plateau at 1/2, Eqs. (4.5) to (4.7)
  open4     four legs, open rungs. The same, Eqs. (4.8) to (4.10)
Where the paper prints square roots, the reference is
(rational + sqrt2 √2 + sqrt3 √3 + sqrt6 √6)/denominator.
"""
import csv
import json
from fractions import Fraction
import numpy as np

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

series = {}
for run in result:
    # Solve Σ_m c[m, n] Δ^m = excitation energy at order n.
    powers = np.vander(run["Delta"], increasing=True)
    c = np.linalg.solve(powers, np.array(run["excitation"]))
    # The flip costs h - hc at a lower end, and hc - h at an upper end or for a gap.
    field = -c if run["end"] == "hc1" else c
    field[0, 0] += run["h"]
    for m, terms in enumerate(field):
        series[run["ladder"], f"{run['end']} Delta^{m}"] = terms

for row in reference:
    calculated = series[row["model"], row["observable"]][int(row["power"])]
    residual = calculated - float(Fraction(row["source"]))
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")

printed = {(row["model"], row["observable"], int(row["power"])) for row in reference}
others = [abs(x) for (ladder, name), terms in series.items() for n, x in enumerate(terms)
          if (ladder, name, n) not in printed]
print("Largest term that the paper does not have:", max(others))
