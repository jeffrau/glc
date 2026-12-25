"""Compare with Oitmaa and Hamer, Phys. Rev. B 77, 224435 (2008), Figs. 2 to 5 and 10.

  energy   Fig. 2, E₀ + D per spin       moment  Fig. 3, staggered moment per spin
  axis     Fig. 4, magnons at D = 1      gap     Fig. 5, magnon energy at k = 0
  plane1   Fig. 10, magnons at D = -1    plane5  Fig. 10, magnons at D = -5
x is D, or the position along the path in the figure with each side of length one. `resolution` is
half the height of a marker. Fig. 3 also has error bars at D ≤ 0.2, up to 0.02, which are not used.
All energies are in units of J.

The series contain only even powers of λ. The paper extrapolates them to λ = 1 with Padé or
integrated differential approximants and does not say which. Here they are Padé approximants, [3/3]
in λ² for order 12 and [3/2] for orders 10 and 11. Because this is a choice, the rows are not graded.
comparison.csv also has the first positive pole in λ² and the approximants with the numerator degree
one lower and one higher.
"""
import csv
import json
import glc

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

for row in reference:
    quantity, x = row["observable"], float(row["x"])
    if quantity == "axis":
        series = result["easy axis"]["1"]["magnon"][round(10*x)]
    elif quantity in ("plane1", "plane5"):
        series = result["easy plane"][row["model"]][round(10*x)]
    elif quantity == "gap":
        series = result["easy axis"][f"{x:g}"]["magnon"][0]
    else:
        series = result["easy axis"][f"{x:g}"][quantity]
    shift = x if quantity == "energy" else 0  # E₀ + D

    even = series[::2]
    n = len(even) - 4  # degree of the denominator
    lower, pade, higher = [glc.pade(even, 3 + k, n - k) for k in (-1, 0, 1)]
    poles = [z.real for z in pade.poles if z.real > 0 and abs(z.imag) < 1e-9]
    calculated = pade.evaluate(1) + shift
    row.update(actual=calculated, residual=calculated - float(row["source"]), status="ungraded",
               first_positive_pole=min(poles, default=""),
               lower_numerator=lower.evaluate(1) + shift,
               higher_numerator=higher.evaluate(1) + shift)

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(abs(row["residual"]) <= float(row["resolution"]) for row in reference), "of",
      len(reference), "lie within half a marker of the figure")
