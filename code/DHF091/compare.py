"""Compare with Singh and Elstner, Phys. Rev. Lett. 81, 4732 (1998).

    gap_zero, gap_af    triplet energy at q = 0 and Q_AF, Table I
    chi_zero, chi_af    susceptibility χ at q = 0 and Q_AF, Table II
Powers of λ = J/J⊥, with energies in units of J⊥. The tables go to order 10. The comparison goes
to order 9, and to order 7 for χ(Q_AF).

The paper does not define χ. Its value 1/4 for separate dimers fixes the convention: the response
per spin to a field with weights ±1/2 on the two layers. GLC has weights ±1, so χ is a quarter of
its result at both wavevectors.

From order 4 on the printed χ carries small errors. For example, the fourth-order coefficient at
q = 0 is 16445/128 = 128.4765625, and the table has 128.47656250174.
"""
import csv
import json

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

for row in reference:
    calculated = result[row["observable"]][int(row["power"])]
    if row["observable"].startswith("chi"):
        calculated /= 4
    residual = calculated - float(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
