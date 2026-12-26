"""Compare with Schäfer, Hagymási, Singh, Gingras and Reuther, arXiv:2612.15644.

Models: f3a is the XX model (Fig. 3a), s1a has Jz/J = 0.011/0.0635 (Fig. S1a).
  hexagon  energy per spin through two hexagons
  tetra    energy per spin through six tetrahedra after Euler resummation
  weight   Fig. S3: contribution |W| of each cluster of two or three hexagons to the
           ground-state energy, not yet multiplied by its number of positions. The paper does
           not define its cluster labels, so x numbers the weights from the largest down.
The paper does not say where the Euler resummation starts. Averaging the sums S_m through m
tetrahedra with binomial weights, 2^-5 Σ_{m=1..6} binomial(5, m-1) S_m, fits the curves. Since
this rule is inferred, the tetra readings are not graded.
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
    run = result[row["model"]]
    if row["observable"] == "tetra":
        t = run["tetra"]["T"].index(float(row["x"]))
        S = [energy[t] for energy in run["tetra"]["E"]]
        calculated = glc.euler(increments=np.diff(S[1:7], prepend=0).tolist(), start=1)
    elif row["observable"] == "hexagon":
        t = run["hexagon"]["T"].index(float(row["x"]))
        one, two = run["hexagon"]["one"][t], run["hexagon"]["two"][t]
        # Six spins for each hexagon, which is coupled to six others. This makes three pairs.
        calculated = (one + 3*(two - 2*one)) / 6
    else:
        one, two, *three = run["ground"]
        # A cluster of three contains two coupled pairs and three single hexagons.
        weights = {"2": [two - 2*one], "3": [E - 2*(two - 2*one) - 3*one for E in three]}
        calculated = sorted(map(abs, weights[row["power"]]), reverse=True)[int(row["x"]) - 1]
    residual = calculated - float(row["source"])
    if row["tolerance"] == "":
        status = "ungraded"
    else:
        status = "match" if abs(residual) <= float(row["tolerance"]) else "mismatch"
    row.update(actual=calculated, residual=residual, status=status)

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
graded = [row for row in reference if row["status"] != "ungraded"]
print(sum(row["status"] == "match" for row in graded), "of", len(graded), "agree")
print("Largest difference for tetrahedra:",
      f"{max(abs(row['residual']) for row in reference if row['status'] == 'ungraded'):.1e}")
