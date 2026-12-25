"""Compare with Schmidt, Hauser, Lohmann and Richter, Phys. Rev. E 95, 042110 (2017).

Figure 5 (spin 1/2) and Fig. 6(a) (spin 1) show the heat capacity per spin of the cuboctahedron
against T/[S(S + 1)], which is x in reference.csv. Two curves use the series through β¹¹:
    raw heat capacity    the sum Σ_n c_n βⁿ
    heat capacity [5/6]  its Padé approximant, of degree 5 over degree 6 in β
The tolerance covers the width of the printed line.
"""
import csv
import json
from fractions import Fraction
import glc

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

pade = {name: glc.pade(c, 5, 6) for name, c in result.items()}

for row in reference:
    name = row["model"]
    S = float(Fraction(name.split("=")[1]))
    beta = 1/(S*(S + 1) * float(row["x"]))
    if "raw" in row["observable"]:
        calculated = sum(c * beta**n for n, c in enumerate(result[name]))
    else:
        calculated = pade[name].evaluate(beta)

    residual = calculated - float(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
