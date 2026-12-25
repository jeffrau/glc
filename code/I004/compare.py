"""Compare with Albuquerque, Hamer and Oitmaa, Phys. Rev. B 79, 054412 (2009).

  energy     Fig. 1, Néel expansion, per spin      moment   Fig. 4(a), staggered moment per spin
  pole       Fig. 4(b), λ where the moment vanishes, from its Dlog Padé approximant
  band       Fig. 3(a), large D at D/J = -2        gap      Fig. 3(b), the same at q = π
  defect     Fig. 6(b), holon-spinon at D/J = 1    defectgap  Fig. 6(c), the same at q = 0
  field      Sec. III C, gap at D = 0 from the staggered-field expansion
  huse       the same after the change of variable δ = 1 - √(1 - λ)
x is q/π for the two bands and D/J otherwise. Energies are in units of J. `resolution` is half the
height of a marker, or the quoted uncertainty for the last two.

The paper extrapolates with Padé approximants and does not say which. Here they are nearly
diagonal: [7/7] in λ or δ for order 14, and in λ² for the Néel series, which are even, [5/4] for
order 18 and [4/3] for order 14. The Dlog Padé approximant for `pole` is [4/4] in λ². Because this is
a choice, the rows are not graded.
comparison.csv also has the first positive pole of the approximant, in its own variable, and the
values with the numerator degree one lower and one higher. For `pole` it has λ².
"""
import csv
import json
import numpy as np
import glc

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

def first_positive_pole(fit):
    return min([z.real for z in fit.poles if z.real > 0 and abs(z.imag) < 1e-9], default="")

# λ = 2δ - δ². Powers through δ¹⁴ are complete.
field = result["staggered-field gap"]
huse = np.polynomial.Polynomial(field)(np.polynomial.Polynomial([0, 2, -1])).coef[:15]

for row in reference:
    quantity, x = row["observable"], float(row["x"])
    unit, variable = 1, 1  # energy unit over J, and the value of λ for the full Hamiltonian
    if quantity in ("band", "gap"):
        D = 2 if quantity == "band" else -x  # |D|/J
        unit, variable = D, 1/D
        series = result["large D"][round(20*x) if quantity == "band" else 20]
    elif quantity in ("energy", "moment", "pole"):
        series = result["Néel"][f"{x:g}"]["energy" if quantity == "energy" else "moment"][::2]
    elif quantity == "defect":
        series = result["holon-spinon band"][round(20*x) + 10][::2]
    elif quantity == "defectgap":
        series = result["holon-spinon gap"][f"{x:g}"][::2]
    else:
        series = field if quantity == "field" else huse

    if quantity == "pole":
        pole = first_positive_pole(glc.dlog_pade(series, 4, 4))
        calculated = pole**0.5
        lower = higher = ""
    else:
        m = len(series)//2
        n = len(series) - 1 - m
        fit = glc.pade(series, m, n)
        calculated = unit*fit.evaluate(variable)
        pole = first_positive_pole(fit)
        lower = unit*glc.pade(series, m - 1, n + 1).evaluate(variable)
        higher = unit*glc.pade(series, m + 1, n - 1).evaluate(variable)
    row.update(actual=calculated, residual=calculated - float(row["source"]), status="ungraded",
               first_positive_pole=pole, lower_numerator=lower, higher_numerator=higher)

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(abs(row["residual"]) <= float(row["resolution"]) for row in reference), "of",
      len(reference), "lie within half a marker or the quoted uncertainty")
