"""Compare with Oitmaa and Singh, Phys. Rev. B 85, 014428 (2012), Figs. 3 to 5.

  triplet   Figs. 3 and 4, triplet energies. Model "4_1" is J⊥/J1 = 4 and the upper band, "4_0" the
            lower band. x counts the steps along Γ, K, M, Γ, with five for each side. The legends
            write J2 for J⊥. The energies are in units of J⊥, since the gap in Fig. 5 goes to 1 at
            large J⊥.
  critical  Sec. II, J1/J⊥ where the gap at Γ vanishes, for the spin in "model".
`resolution` is the radius of a marker or the error bar if that is larger, and the quoted uncertainty
for `critical`.

The paper extrapolates with Padé approximants and does not say which. Here the value is the median of
the three with the full order and degrees that differ by at most two, such as [4/6], [5/5] and
[6/4]. An approximant with a pole between 0 and J1/J⊥ is left out. If none is left, the value is the
sum of the series (bare). Because this is a choice, the rows are not graded.
"""
import csv
import json
from statistics import median
import numpy as np
import glc

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

def pades(series):
    n = (len(series) - 1)//2
    return [glc.pade(series, n + k, n - k) for k in (-1, 0, 1)]

def real_positive(z):
    return [x.real for x in z if x.real > 0 and abs(x.imag) < 1e-8]

for row in reference:
    if row["observable"] == "critical":
        # As in the paper: the gap vanishes as |λ - λc|^ν with ν = 0.71, so its power 1/ν has a
        # simple zero.
        gap = glc.Series(result[row["model"]][0][0])
        values = []
        for fit in pades(gap.power(1/0.71).coefficients):
            zero = min(real_positive(np.roots(fit.numerator[::-1])))
            if not any(pole <= zero for pole in real_positive(fit.poles)):
                values.append(zero)
        bare = ""
    else:
        ratio, band = map(int, row["model"].split("_"))  # J⊥/J1, and 0 or 1
        spin = "0.5" if ratio in (2, 4) else "1.5"
        series = result[spin][int(row["x"])][band]
        values = [fit.evaluate(1/ratio) for fit in pades(series)
                  if not any(pole <= 1/ratio for pole in real_positive(fit.poles))]
        bare = np.polynomial.polynomial.polyval(1/ratio, series)
    calculated = median(values) if values else bare
    row.update(actual=calculated, residual=calculated - float(row["source"]), status="ungraded",
               bare=bare)

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(abs(row["residual"]) <= float(row["resolution"]) for row in reference), "of",
      len(reference), "lie within the marker or error bar")
