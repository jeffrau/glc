"""Compare with Betts and Lee, Phys. Rev. Lett. 20, 1507 (1968), Eqs. (3) and (6).

The paper prints the coefficients of Kⁿ in C/k and Y.
All these terms of Y differ, because Eq. (6) counts each pair of sites once and Eq. (5) twice. The
authors' later paper, Can. J. Phys. 48, 1566 (1970), prints the same terms as Y/2. It also corrects
Y/2 from K⁴ on, Eq. (9.5), and C from K⁷ on, Eq. (9.3). The calculation agrees with the corrected
series.
"""
import csv
import json

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

for row in reference:
    calculated = result[row["observable"]][int(row["power"])]
    residual = calculated - float(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
