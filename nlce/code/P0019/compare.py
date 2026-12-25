"""Compare with the thin curves in Tang, Iyer and Rigol, Phys. Rev. B 91, 174413 (2015), Figs. 3 and 4.

Energy, entropy and heat capacity per site with J = k_B = 1, summed through clusters of the number of
sites in the figure's key (the column "power"). "sq" is the square lattice of Fig. 3 and "hc" the
honeycomb lattice of Fig. 4, "c" is the clean and "d" the disordered system.

In Fig. 3(b) and (c) the two disordered curves labelled l = 13 and 14 are the sums through 12 and 13
sites, which shows at the two lowest temperatures. In Fig. 3(a) the same labels are right. The
second number printed below counts the readings that agree with this correction.
"""
import csv
import json

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

agree_corrected = 0
for row in reference:
    run, sites = result[row["model"]], int(row["power"])
    at = run["T"].index(float(row["x"]))
    calculated = run[row["series"]][sites - 1][at]
    residual = calculated - float(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

    if row["observable"] in ("f3b_d13", "f3b_d14", "f3c_d13", "f3c_d14"):
        calculated = run[row["series"]][sites - 2][at]
    agree_corrected += abs(calculated - float(row["source"])) <= float(row["tolerance"])

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
print("With the corrected labels in Fig. 3(b) and (c),", agree_corrected, "would agree")
