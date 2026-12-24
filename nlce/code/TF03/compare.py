import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "reference.csv": "4c3c051355fc40077a08c5a8b4c2c7c484f361d7e446648c412f05cb5416d3ae"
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


import json, csv

with open("result.json") as f:
    data = json.load(f)
with open("reference.csv") as f:
    targets = list(csv.DictReader(f))

results = []
for row in targets:
    x, n = float(row["x"]), int(row["power"])
    value = data[str(x)][row["observable"]][n-1]
    diff = value - float(row["source"])
    curvature = row["observable"] == "curvature"
    # Fig. 1(a) has a finite intercept. Eq. (2.3) includes an extra x squared.
    results.append(dict(row, actual=value, residual=diff, eq23=x*x*value if curvature else "",
                        eq23_residual=x*x*value-float(row["source"]) if curvature else "",
                        status=
                        "match" if abs(diff) <= float(row["tolerance"]) else "mismatch"))
with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=results[0])
    writer.writeheader()
    writer.writerows(results)
