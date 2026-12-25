"""Compare with Oitmaa and Singh, Phys. Rev. B 84, 094424 (2011), Figs. 8 and 9.

Energy per spin of the staggered dimer state in units of J1, against x = J2/J1. `resolution` is half
the error bar plus half the width of the line.

The paper extrapolates to λ = 1 with Padé and Dlog Padé approximants in λ and in 2λ - λ², and does not
say which it uses for this state. Here the value is the median of the approximants [3/5], [4/4] and
[5/3] in λ. An approximant with a pole at 0 < λ ≤ 1 is left out. Because this is a choice, the rows
are not graded. comparison.csv also has the sum of the series (bare), the three approximants and the
first positive pole of each.
"""
import csv
import json
from statistics import median
import glc

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

for row in reference:
    energy = result[row["model"]][str(float(row["x"]))]
    accepted = []
    for m, n in [(3, 5), (4, 4), (5, 3)]:
        fit = glc.pade(energy, m, n)
        value = fit.evaluate(1)
        pole = min([z.real for z in fit.poles if z.real > 0 and abs(z.imag) < 1e-8], default=None)
        if pole is None or pole > 1:
            accepted.append(value)
        row.update({f"fit_{m}_{n}": value, f"first_pole_{m}_{n}": pole})
    calculated = median(accepted)
    row.update(actual=calculated, residual=calculated - float(row["source"]), status="ungraded",
               bare=sum(energy))

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(abs(row["residual"]) <= float(row["resolution"]) for row in reference), "of",
      len(reference), "lie within the error bar")
