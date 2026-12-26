"""Compare with the curves in Khatami and Rigol, Phys. Rev. B 83, 134431 (2011), Figs. 4, 5 and 6.

Energy E, entropy S, heat capacity Cv and uniform susceptibility chi per spin, with k_B = 1. With
S_n the sum through n squares, a curve shows one of these ("method" in the table):
  bare    S_n
  Euler3  the Euler sum over the terms after S_3, through five squares (Euler_5 in the key of Fig. 4)
  Wynn1   one cycle of Wynn's algorithm, through five squares (Wynn_3 in the key)
  avg3    the solid curves, the mean of the Euler and Wynn estimates through five and six squares
"""
import csv
import json
import numpy as np
import glc

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

def euler(S, n):
    return glc.euler(increments=np.diff(S[:n+1], prepend=0).tolist(), start=4)

def wynn(S, n):
    return glc.wynn(partial_sums=S[:n+1], cycles=1)

without_wynn5 = []
for row in reference:
    n, run = int(row["power"]), result[row["model"]]
    at = run["T"].index(float(row["x"]))
    S = [values[at] for values in run[row["series"]]]
    if row["method"] == "bare":
        calculated = S[n]
    elif row["method"] == "Euler3":
        calculated = euler(S, n)
    elif row["method"] == "Wynn1":
        calculated = wynn(S, n)
    else:
        calculated = (euler(S, 5) + wynn(S, 5) + euler(S, 6) + wynn(S, 6))/4

    residual = calculated - float(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

    # wynn(S, 5) has a pole near T = 0.85 in E, 0.97 in S and 1.36 in Cv. The published curves
    # pass these temperatures smoothly. Try the mean of the other three where the four disagree.
    if row["status"] == "mismatch":
        mean = (euler(S, 5) + euler(S, 6) + wynn(S, 6))/3
        without_wynn5.append(abs(mean - float(row["source"])) <= float(row["tolerance"]))

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
print("Without the Wynn estimate through five squares,", sum(without_wynn5), "of the other",
      len(without_wynn5), "would agree")
