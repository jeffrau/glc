"""Compare with Schwenke and Brenig, Z. Naturforsch. A 81, 395 (2026), arXiv:2511.15811.

  energy  energy per site over |K|, summed through n sites, Fig. 2(a)
  euler   the same after the Euler transform, Fig. 2(b)
  heat    heat capacity in J/(K mol) after the Euler transform, Fig. 3(e). The column "x" is in
          kelvin and "temperature" is k_B T/|K| with |K| = 10.1 meV.
The Euler transform, Eq. (6), replaces the sums S_m, ..., S_n by the averages of neighbours
until one number is left. The paper does not give the first sum. The curves fit m = 4.
"""
import csv
import json
import numpy as np
import glc

R = 8.31446261815324  # J/(K mol)

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

from_start = []
for row in reference:
    n, at = int(row["power"]), result["T"].index(float(row["temperature"]))
    if row["observable"] == "heat":
        S = [0] + [R*values[at] for values in result["heat"]]  # S[n] is the sum through n sites
    else:
        S = [0] + [values[at] for values in result["energy"]]
    # The average of S_4 ... S_n transforms the steps from number 5 on.
    steps = np.diff(S[:n+1], prepend=0).tolist()
    calculated = S[n] if row["observable"] == "energy" else glc.euler(increments=steps, start=5)

    residual = calculated - float(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")
    if row["observable"] != "energy":
        other = glc.euler(increments=steps, start=1)
        from_start.append(abs(other - float(row["source"])) <= float(row["tolerance"]))

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
print("With the Euler transform from S_0 = 0,", sum(from_start), "of", len(from_start), "would agree")
