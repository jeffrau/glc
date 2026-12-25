"""Compare with Butera, Comi and Guttmann, Phys. Rev. B 67, 054402 (2003).

The report hep-lat/0204007 by Butera and Comi lists, in powers of K = J/kT and for spins s = Sᶻ/S,
  nn     <s_0 s_δ> for nearest neighbours, Eq. (2)
  chi    Σ_r <s_0 s_r>, Eq. (3)
  mu2    Σ_r r² <s_0 s_r>, Eq. (4)
  four   Σ_xyz <s_0 s_x s_y s_z>_c, Eq. (5)
Models sq1, sq2 and sq3 have S = 1/2, 1 and 3/2.

The runs with exchange -Sᶻ_i Sᶻ_j are series in 1/T. There K = S²/T, so the coefficient of Kⁿ
is the one of T⁻ⁿ divided by S²ⁿ. Each spin in the correlation gives another factor 1/S.
"""
import csv
import json
from fractions import Fraction

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

series = {}
for model, S in [("sq1", Fraction(1, 2)), ("sq2", Fraction(1)), ("sq3", Fraction(3, 2))]:
    correlations = {tuple(r): [Fraction(c) / S**(2*n + 2) for n, c in enumerate(a)]
                    for r, a in result[model]["correlations"]}
    orders = range(len(correlations[0, 0, 0]))
    series[model, "nn"] = correlations[1, 0, 0]
    series[model, "chi"] = [sum(a[n] for a in correlations.values()) for n in orders]
    series[model, "mu2"] = [sum((x*x + y*y) * a[n] for (x, y, _), a in correlations.items())
                            for n in orders]
    series[model, "four"] = [Fraction(c) / S**(2*n + 4)
                             for n, c in enumerate(result[model]["T^3 chi4"])]

# For S = 1/2 the runs with s = ±1 reach higher orders. There are two bonds per site,
# so d(ln Z)/dK = 2 <s_0 s_δ>.
series["sq1", "nn"] = [n*Fraction(c)/2 for n, c in enumerate(result["sq1"]["ln Z"])][1:]
series["sq1", "chi"] = [Fraction(c) for c in result["sq1"]["T chi"]]
series["sq1", "four"] = [Fraction(c) for c in result["sq1"]["T^3 chi4"]]

for row in reference:
    calculated = series[row["model"], row["observable"]][int(row["power"])]
    residual = calculated - Fraction(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if residual == 0 else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
