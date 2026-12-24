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
    "reference.csv": "e367e41167beec040f21c86f96c9371b79ece9d5fba8792ef67b6d6551e518da"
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


def key(row):
    return (row['model'], row['observable'], int(row['power']))

import csv, json

with open("result.json") as f:
    data = json.load(f)
with open("reference.csv") as f:
    targets = list(csv.DictReader(f))

with open("elbows.json") as f:
    grids = json.load(f)[0]
results = []
for row in targets:
    n = int(row["power"])
    key, T = row["model"], float(row["x"])
    alternative = ""
    if key in ("squares", "wynn"):
        with open("temperatures.json") as f:
            j = json.load(f).index(T)
        seq = [z[j] for z in data["square"][:n]]
        if key == "wynn":
            prev = [0.]*len(seq)
            for _ in range(4):
                prev,seq = seq,[prev[k+1]+1/(b-a) for k,(a,b) in enumerate(zip(seq,seq[1:]))]
        actual = seq[-1]
    else:
        j = grids[key].index(T)
        op = int(row["component"])
        actual = data[key][op][n-8][j]
        alternative = data["omit"+key][op][n-8][j]
    delta = actual - float(row["source"])
    status = "match" if abs(delta) <= float(row["tolerance"]) else "mismatch"
    results.append(dict(row, excluding_holes=alternative, actual=actual, residual=delta, status=status))

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=results[0])
    writer.writeheader()
    writer.writerows(results)
