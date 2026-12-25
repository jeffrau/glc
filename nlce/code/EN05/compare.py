"""Compare with the curves and markers in Kallin et al., Phys. Rev. Lett. 110, 135702 (2013).

  critical_α   Fig. 3 inset, corner term c_α at h/J = 3.044 against x = 1/√O
  field_O      Fig. 2, corner term c_2 against x = h/J at order O
  line_h       Fig. 4(a), line term s_1 per unit length at 1000 h/J against x = 1/√O
The column "power" is the order O, the number of sites of the largest rectangle. The tolerance is
the precision with which a point can be read off the figure.

The corner terms in Figs. 2 and 3 are for two corners, while GLC gives one. This follows from the
paper alone. The lines drawn in the inset of Fig. 3 fall by 0.0281 and 0.0106 per unit of ln √O
for α = 1 and 2. The main panel and the text give 0.0140 and 0.0053, which is half. Note 21 says
that the value from the earlier series, dashed in Fig. 2, is for two corners as well.
"""
import csv
import json

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

for row in reference:
    figure, label = row["observable"].split("_")
    if figure == "critical":
        calculated = 2*result["corner"]["3.044"][label][row["power"]]
    elif figure == "field":
        calculated = 2*result["corner"][str(float(row["x"]))]["2"][row["power"]]
    else:
        calculated = result["line"][str(int(label)/1000)]["1"][row["power"]]
    residual = calculated - float(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
