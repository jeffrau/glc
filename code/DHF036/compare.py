"""Compare with Knetter et al., Phys. Rev. Lett. 85, 3958 (2000), page 2.

The text states that two triplets on neighbouring dimers interact with energy -x, -x/2 and
x/2 for total spin S = 0, 1 and 2, and that the bound states disperse only from x³ on.
  linear_interaction  coefficient of x in the energy of the pair
  dispersion_onset_i  first power of x at which the energy of branch i depends on momentum
  first_motion        lowest onset of the bound states, which have S = 0 or 1
The four pair states of each spin form two branches of two states at the momenta used here.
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
for S in range(3):
    # Two states times 2S+1 spin projections. The branches first separate at order x².
    E = np.array([sorted((energy for multiplicity, energy in poles if multiplicity == 2*(2*S+1)),
                         key=lambda energy: energy[2]) for poles in result])
    series[f"S{S}", "linear_interaction"] = E[0, 0, 1]
    # E has axes momentum, branch and power of x. Find the spread over the momenta.
    moves = np.ptp(E, axis=0) > 1e-10
    for i in range(2):
        series[f"S{S}", f"dispersion_onset_{i}"] = int(np.argmax(moves[i]))
series["bound", "first_motion"] = min(series[f"S{S}", f"dispersion_onset_{i}"]
                                      for S in range(2) for i in range(2))

for row in reference:
    calculated = series[row["model"], row["observable"]]
    residual = calculated - float(Fraction(row["source"]))
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
