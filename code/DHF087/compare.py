"""Compare with Coester, Malitz, Fey and Schmidt, Phys. Rev. B 88, 184402 (2013).

  tfim_diamond lower      gap of the unfrustrated chain, Eq. (9). The paper prints a factor √2
                          in every odd power, which is left out of the reference values.
  tfim_flux isolated      ω̄₁ of the frustrated chain, Eq. (11)
  tfim_flux lower, upper  ω̄₂ and ω̄₃, Eq. (12), with the upper and lower signs

The mismatches come from two errors in the printed series, which are tested at the end.
  Eq. (9) leaves out the motion of a flip by more than four cells. This matters from x⁹ on.
  Eq. (11) contains the energy of the state without a flip on an open chain of eight
  plaquettes. The energy of an excitation should not include it.
"""
import csv
import json
from fractions import Fraction
from math import sqrt
import numpy as np

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

names = ["lower", "isolated", "upper"]  # in order of energy
series = {(model, name): np.array(energy) for model in ("tfim_diamond", "tfim_flux")
          for name, energy in zip(names, result[model])}
series["tfim_diamond", "lower"][1::2] /= sqrt(2)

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

# The two errors. Neither series below enters the comparison above.
short = np.array(result["four cells"][0])
short[1::2] /= sqrt(2)
vacuum = np.array(result["eight plaquettes"])
vacuum[0] = 0  # The paper has the constant right.
for text, model, name, test in [
        ("Eq. (9) with motion by at most four cells:", "tfim_diamond", "lower", short),
        ("Eq. (11) with the energy of eight plaquettes:", "tfim_flux", "isolated",
         series["tfim_flux", "isolated"] + vacuum)]:
    rows = [row for row in reference if (row["model"], row["observable"]) == (model, name)]
    found = [abs(test[int(row["power"])] - float(Fraction(row["source"]))) <= float(row["tolerance"])
             for row in rows]
    print(text, sum(found), "of", len(rows), "agree")
