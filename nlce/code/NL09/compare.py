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

R = 8.31446261815324  # J/(K mol)

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

def euler(sums):
    while len(sums) > 1:
        sums = [(s + t)/2 for s, t in zip(sums, sums[1:])]
    return sums[0]

from_start = []
for row in reference:
    n, at = int(row["power"]), result["T"].index(float(row["temperature"]))
    if row["observable"] == "heat":
        S = [0] + [R*values[at] for values in result["heat"]]  # S[n] is the sum through n sites
    else:
        S = [0] + [values[at] for values in result["energy"]]
    calculated = S[n] if row["observable"] == "energy" else euler(S[4:n+1])

    residual = calculated - float(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")
    if row["observable"] != "energy":
        from_start.append(abs(euler(S[:n+1]) - float(row["source"])) <= float(row["tolerance"]))

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
print("With the Euler transform from S_0 = 0,", sum(from_start), "of", len(from_start), "would agree")
