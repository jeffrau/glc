"""Compare with Rigol, Bryant and Singh, Phys. Rev. Lett. 97, 187202 (2006), Figs. 1, 2 and 4.

Entropy and heat capacity per site with k_B = 1, summed through n triangles (column "power").
The rows "graphs" are the numbers of topologically distinct clusters with n triangles, which
the text gives as 1, 1, 1, 2, 2, 5 for n = 1 to 6.
"""
import csv
import json

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

for row in reference:
    run, n = result[row["model"]], int(row["power"])
    if row["observable"] == "graphs":
        calculated = run["graphs"][n]
    else:
        calculated = run[row["channel"]][n][run["T"].index(float(row["temperature"]))]

    residual = calculated - float(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
