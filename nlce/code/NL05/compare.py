import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "reference.csv": "8c205336bf6abcfe73f9736755ea12d0a0ec6207214afa43d696497ccf88cfb5"
}
for filename, digest in inventory.items():
    with open(filename, newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        rows = list(reader)
    if not rows or len(reader.fieldnames) != len(set(reader.fieldnames)):
        raise ValueError(f"Missing rows or duplicate columns in {filename}")
    if any(None in r or None in r.values() or any(not r[k].strip() for k in r.keys() & value_fields)
           for r in rows):
        raise ValueError(f"Incomplete reference in {filename}")
    keys = sorted(sorted((k, v) for k, v in row.items() if k not in value_fields) for row in rows)
    if sha256(json.dumps(keys).encode()).hexdigest() != digest:
        raise ValueError(f"Changed reference keys or allowances in {filename}")


with open("result.json") as f:
    data = json.load(f)
with open("reference.csv") as f:
    targets = list(csv.DictReader(f))

from math import fsum, isfinite

# Entries give the dimer count, translations per twelve-spin cell,
# and all proper connected children with their embedding multiplicities.
# Only complete triangles link dimers. Reject an incomplete J3 contact.
with open("embeddings.json") as f:
    subclusters = json.load(f)
assert set(data["graphs"]) == set(subclusters)
index = {t:i for i,t in enumerate(data["temperatures"])}
results = []
def dimer_sum(row, n):
    k = index[float(row["x"])]

    weights = {}
    bulk = []
    for g,(order,embeddings,children) in subclusters.items():
        if order > n:
            continue
        raw = data["graphs"][g][row["observable"]][k]
        weights[g] = raw - fsum(count*weights[h] for h,count in children.items())
        bulk.append(embeddings*weights[g])
    value = fsum(bulk)/12
    assert isfinite(value)
    return value

for row in targets:
    order = int(row["power"])
    value = dimer_sum(row, order)
    swapped = dimer_sum(row, 11-order)
    delta = value - float(row["source"])
    status = "match" if abs(delta) <= float(row["tolerance"]) else "mismatch"
    results.append(dict(row,actual=value,residual=delta,status=status,swapped=swapped,swapped_residual=swapped-float(row["source"])))

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=results[0])
    writer.writeheader()
    writer.writerows(results)
