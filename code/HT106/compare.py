"""Compare with Parkinson, J. Phys.: Condens. Matter 16, S5233 (2004), Tables 1 and 2.

The paper splits the series of an open chain of N spins into bulk and surface terms,
    χT = Σ_i (N b_i + s_i) βⁱ,   C_v = Σ_i (N b_i + s_i) βⁱ,
where s_i belongs to both ends together. Table 1 lists i! b_i and i! s_i for the
susceptibility, Table 2 (i-2)! b_i and (i-2)! s_i for the specific heat. The infinite chain
gives b_i. The open chain then gives s_i.

Eight values for the specific heat at S = 1 disagree. The calculated ones are 3, 3, 2 and 2 times
the printed ones at β⁵, β⁶, β⁷ and β⁹. At β⁶ the sign of the printed surface term, +368/3², is wrong too.
"""
import csv
import json
from fractions import Fraction
from math import factorial

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

for row in reference:
    run = result[row["model"]]
    quantity, part = row["observable"].split("_")  # for example heat_surface
    i = int(row["power"])
    if quantity == "chi":
        name, factor = "T chi", factorial(i)
    else:
        name, factor = "C", factorial(max(i-2, 0))
    bulk = run["infinite"][name][i]
    if part == "bulk":
        calculated = factor*bulk
    else:
        calculated = factor*(run["open"][name][i] - run["N"]*bulk)

    residual = calculated - float(Fraction(row["source"]))
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
