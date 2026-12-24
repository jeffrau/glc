import math, csv, json
from fractions import Fraction

import math, csv, json
import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "reference.csv": "9372a06fdd7f03624bda5f05152e74f872f477ca388fb0924d13f0efb0f119f3"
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


import csv, json

with open("result.json") as f:
    data = json.load(f)
with open("reference.csv") as f:
    targets = list(csv.DictReader(f))

# Keep the printed gaps for every verdict. Test the proposed label mapping separately.
hypothesis = {"2.3":"2.1", "2.4":"2.3", "2.5":"3.0", "3.0":"5.0"}
results = []
diagnostic = []
for row in targets:
    gap, obs, order = row["model"], row["observable"], row["power"]
    def prediction(g):
        block = data[g+"_"+order]
        return block[obs][block["T"].index(float(row["x"]))]
    actual = prediction(gap)
    delta = actual - float(row["source"])
    status = "match" if abs(delta) <= float(row["tolerance"]) else "mismatch"
    results.append(dict(row, actual=actual, residual=delta, status=status))
    if obs != "Szz":
        diagnostic.append(abs(prediction(hypothesis[gap])-float(row["source"]))/float(row["tolerance"]))
print("Alternative labels within line width", sum(x<=1 for x in diagnostic), "of", len(diagnostic), "max ratio", max(diagnostic))

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=results[0])
    writer.writeheader()
    writer.writerows(results)
