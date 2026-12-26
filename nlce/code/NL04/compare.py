"""Compare with the curves in Applegate et al., Phys. Rev. Lett. 109, 097205 (2012).

Heat capacity and entropy per Yb over k_B, in Figs. 2, 3 and S2 to S4. A curve is either the
sum through n tetrahedra or an Euler average over the last orders, Eq. (5),
    P3E = S0 + S1 + S2 + S3/2,  P4E = P3E + (S3 + S4)/4,
where S_n is the contribution of order n.
"""
import csv
import json
import numpy as np
import glc

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

for row in reference:
    name, order = row["model"].rsplit("_", 1)  # for example Ross_05 (λ = 0.5) and order 4
    run = result[name]
    at = run["T"].index(float(row["x"]))
    P = [values[at] for values in run[row["series"]]]  # sums through orders 0, 1, 2, ...

    P = P[:int(order)+1]
    if row["method"] == "bare":
        calculated = P[-1]
    else:
        calculated = glc.euler(increments=np.diff(P, prepend=0).tolist(), start=3)

    residual = calculated - float(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
