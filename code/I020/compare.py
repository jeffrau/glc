"""Compare with Affleck, Gelfand and Singh, J. Phys. A 27, 7313 (1994), Figs. 3 and 4.

E32 is the energy per spin and M32 the sublattice magnetization, both from the [3/2] Padé approximant
and in units of Jx = 1. x is Jy. As in the paper, the energy is fitted in α² and the magnetization
in δ = 1 - √(1 - α²), and both are evaluated at α = 1.

The figures show five approximants with five symbols and do not say which is which. The assignment
    circle [3/2],  square [2/3],  diamond [4/1],  plus [1/4],  cross [2/2]
is inferred from the calculated values. Of all approximants [m/n] with m + n ≤ 5, each of these is the
only one that fits every point of its symbol, in both figures. Because the assignment is inferred, the
rows are not graded. The tolerance is the error of reading the figures.
comparison.csv also has the highest power of α that each approximant uses and its first pole at or
below 1, if there is one. An approximant with such a pole is not a reliable estimate at α = 1. It is
kept because the paper plots it.
"""
import csv
import json
import numpy as np
import glc

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

alpha2 = np.polynomial.Polynomial([0, 2, -1])  # α² = 2δ - δ²

for row in reference:
    quantity, m, n = row["observable"]
    m, n = int(m), int(n)
    # The series have only even powers of α.
    series = result[str(float(row["x"]))][quantity][::2]
    if quantity == "M":
        series = np.polynomial.Polynomial(series)(alpha2).coef[:6]  # complete through δ⁵
    fit = glc.pade(series, m, n)
    calculated = fit.evaluate(1)
    poles = [z.real for z in fit.poles if 0 < z.real <= 1 and abs(z.imag) < 1e-8]
    row.update(actual=calculated, residual=calculated - float(row["source"]), status="ungraded",
               consumed_order=2*(m + n), first_pole=min(poles, default=""))

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(abs(row["residual"]) <= float(row["tolerance"]) for row in reference), "of",
      len(reference), "lie within the reading error")
