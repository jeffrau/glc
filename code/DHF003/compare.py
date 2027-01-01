"""Compare with Schellenberger, Hörmann and Schmidt, Phys. Rev. B 106, 104403 (2022), Figs. 4 and 7(a).

Fig. 4 shows the weights I0, I1 and I2 of σᶻ on one site against J, with h = 1. There
is one curve for the series summed through each order from 1 to 7. In reference.csv the
power is that order and x is J.

Fig. 7(a) is an ungraded diagnostic. Compare by descending energy at each J, with no
assignment to a pole. The allowance is half a plotted stroke in units of 2√3 h.
The paper gives order 8 for the one-particle Hamiltonian and 7 for the pair Hamiltonian.
The hopping order inside the latter and for the free upper edge is uncertain.
"""
import csv
import json
import numpy as np

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

# No spin flip: the square of the mean value, as a series in J.
weights = {"I0": np.convolve(result["mean"], result["mean"])}
# GLC divides the other weights by the number of sites. Only one of the two sites in a cell
# carries the operator, so the weight of that site is twice as large.
weights["I1"] = 2*np.mean(result["one"], axis=0)
weights["I2"] = 2*np.mean(result["two"], axis=0)

columns = ["level1", "level2", "level3", "upper"]
for row in reference:
    J = float(row["x"])
    if row["model"] == "7a":
        calculated = result["gamma"][round(49*J)][columns.index(row["observable"])]
    else:
        series = weights[row["observable"]][:int(row["power"])+1]
        calculated = np.polynomial.polynomial.polyval(J, series)
    residual = calculated - float(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
weights_only = [r for r in reference if r["model"] == "4"]
diagnostic = [r for r in reference if r["model"] == "7a"]
print("Fig. 4", sum(r["status"] == "match" for r in weights_only), "of", len(weights_only), "agree")
print("Fig. 7(a) diagnostic only,", sum(r["status"] == "mismatch" for r in diagnostic),
      "of", len(diagnostic), "outside the plotted half-stroke")
