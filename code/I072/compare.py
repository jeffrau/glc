import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "reference.csv": "52ec60718dd7e4b0ca7b674e6bc3a758093e8b83b53aafd4eab0f15fbff5e56c"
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


import csv
from fractions import Fraction
import json

with open("result.json") as f:
    data = json.load(f)
with open("reference.csv") as f:
    rows = list(csv.DictReader(f))

for row in rows:
    model = row["model"].split("_")[0]
    index = round(100*float(row["x"] or 0.5))
    e0,e1,e2 = data[f"{model}_{index}"]
    assert abs(e1) < 1e-12
    value = e0+e1+e2
    source = float(row["source"])
    delta = value-source
    # Diagnostic only. What if just the quadratic term were per block?
    mixed = e0 + (4 if model=="plaquette" else 2)*e2
    status = "match" if abs(delta)<=float(row["tolerance"]) else "mismatch"
    row.update(actual=value, residual=delta, status=status, mixed=mixed, mixed_residual=mixed-source)
with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0])
    writer.writeheader()
    writer.writerows(rows)
