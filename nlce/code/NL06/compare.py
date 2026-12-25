"""Compare with the curves in Hayre et al., Phys. Rev. B 87, 184423 (2013).

Magnetization over field (μ_B/T), heat capacity over R and entropy over R, per Yb.
A curve is either the sum through order n, or an Euler average over the last orders, Eq. (11),
    P3E = S0 + S1 + S2 + S3/2,  P4E = P3E + (S3 + S4)/4,
where S_n is the contribution of order n.
"""
import csv
import json

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

fields = {"h02": 0.2, "h05": 0.5, "h1": 1, "h3": 3, "h5": 5}  # tesla

for row in reference:
    run = result[row["model"]]
    at = run["T"].index(float(row["x"]))
    quantity = "M" if row["series"] == "M_over_h" else row["series"]
    P = [values[at] for values in run[quantity]]  # sums through orders 0, 1, 2, ...

    if row["method"] == "Euler3":
        calculated = (P[2] + P[3])/2
    elif row["method"] == "Euler4":
        calculated = (P[2] + 2*P[3] + P[4])/4
    else:
        calculated = P[int(row["power"])]
    if quantity == "M":
        calculated /= fields[row["model"].split("_")[1]]

    residual = calculated - float(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
