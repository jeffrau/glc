"""Compare with the black curve, J± = 0, in Fig. 3(b) of Benton et al., PRL 121, 067201 (2018).

Heat capacity per spin against x = T/T_m, with k_B = 1. The column "power" is the number of
tetrahedra in the largest clusters. The tolerance is the width of the line in the figure.

Up to five tetrahedra no cluster has a closed loop. Without J± the energy of a tetrahedron does
not change when all its spins are reversed, so its partition function is the same for either
direction of the spin it shares with the rest of a cluster. The partition function of a cluster is
then a product over tetrahedra, and all orders give the same heat capacity. The comparison
therefore tests the normalization and the temperature scale, but not the order.
"""
import csv
import json

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

for i, row in enumerate(reference):  # result.json has the same points
    calculated = result["C"][row["power"]][i]
    residual = calculated - float(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
print("largest difference between orders 1 to 5:",
      max(max(column) - min(column) for column in zip(*result["C"].values())))
