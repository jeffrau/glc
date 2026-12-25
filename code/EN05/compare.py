"""Compare with the curves and markers in Kallin et al., Phys. Rev. Lett. 110, 135702 (2013).

  Fig2  Fig. 2, line and corner terms for α = 2 against the field "h", at orders 8 and 12
  Fig3  Fig. 3 inset, corner term at h = 3.044 for α = 1, 2 and 10, at orders 4 to 12
  Fig4  Fig. 4(a), line term for α = 1 at h = 3.048, 3.075 and 3.1, at orders 4 to 12
"cutoff" is the order, the number of sites of the largest rectangle. The tolerance is the
precision with which a point can be read off the figure.

The corner terms in Figs. 2 and 3 are for two corners, while GLC gives one. The paper does not say
so, but two things show it. The first is the series of Singh, Melko and Oitmaa, Phys. Rev. B 86,
075106 (2012), dashed in Fig. 2. It gives -0.00152 at h = 4, where the figure has -0.00153 and GLC
-0.00077 for one corner. That series is for two corners according to note 38 of Devakul and Singh,
Phys. Rev. B 90, 064424 (2014), and note 21 here says the same of its logarithm. The second is the
inset of Fig. 3. The fitted lines fall by 0.0281 and 0.0106 per unit of ln √O for α = 1 and 2. The
text gives a_1 = -0.0140 and a_2 = -0.0053 for one corner, half of that.
"""
import csv
import json

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

for row in reference:
    calculated = result[row["h"]][row["quantity"]][row["alpha"]][row["cutoff"]]
    if row["quantity"] == "corner":
        calculated *= 2
    published, tolerance = float(row["source"]), float(row["tolerance"])
    row.update(actual=calculated, residual=calculated - published,
               status="match" if abs(calculated - published) <= tolerance else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
