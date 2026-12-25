"""Compare with Mallayya and Rigol, Phys. Rev. E 95, 033302 (2017), Fig. 12 and Table I.

Fig. 12 shows the average weight of the clusters with L sites (column "power"), Eq. (21),
    |W(O, L)| = |Σ_c W_O(c)| / n_c,
for the entropy, panels a and b, and the occupation of zero momentum, panels c and d. The sum
is the order-L contribution to the expansion, and n_c is the number of clusters per site of the
chain: Table I for the site-based expansion, panels a and c, and 1 for the maximally connected
one, panels b and d.
"""
import csv
import json

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

for row in reference:
    L = int(row["power"])
    if row["model"] == "gaps":  # Table I, all clusters ("total") or up to a reflection ("distinct")
        calculated = result[row["observable"]][L - 1]
    else:
        panel = row["observable"][2]  # in 12a_0, for example
        curve = result[panel]
        at = curve["T"].index(float(row["model"].removeprefix("T=")))
        n_c = result["total"][L - 1] if panel in "ac" else 1
        calculated = abs(curve["increments"][L - 1][at])/n_c

    residual = calculated - float(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
