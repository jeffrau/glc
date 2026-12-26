"""Compare with Figs. 4 and 5 of Bhattaram and Khatami, Phys. Rev. E 100, 013305 (2019).

Energy, heat capacity and entropy per spin, with k_B = 1, against T/J'. The curves come from
complete diagonalization ("MKL" in the legend) through n = 4 or 5 squares, column "power".
"bare" is the plain sum S_n. "euler" applies Euler's transformation "after regular sum of the
first three terms", read here as the sum S_3 through three squares,
    n = 4: S_3 + (S_4 - S_3)/2 = (S_3 + S_4)/2,   n = 5: (S_3 + 2 S_4 + S_5)/4.
Counting the single spin as the first term would not fit the curves at low temperature.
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
    at = result["T"].index(float(row["x"]))
    S = [values[at] for values in result[row["observable"]]]  # S_3, S_4 and S_5
    if row["model"] == "bare":
        calculated = S[-1]
    else:
        S = S[:int(row["power"])-2]
        calculated = glc.euler(increments=np.diff(S, prepend=0).tolist(), start=1)
    residual = calculated - float(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
