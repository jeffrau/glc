import math, csv, json
from fractions import Fraction

import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "reference.csv": "284e9abe8f703d128d84d937bada40551ffda3e80bc4955448168e879c127aa1",
    "tables.csv": "3d7af13a2e88ca558b86371ab04ad6fb1f6bde498f6e63721973d95f99c62658"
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

def read_csv(filename):
    with open(filename, encoding='utf-8', newline='') as stream:
        return list(csv.DictReader(stream))

def require(condition, message):
    if not condition:
        raise ValueError(message)

def write_csv(filename, rows):
    with open(filename, 'w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)

"""Collins, Tables I-III, second-moment ranges."""
import json
from fractions import Fraction


with open("result.json", encoding="utf-8") as stream:
    data = json.load(stream)
references = read_csv("reference.csv")

# The primed columns presume a bipartite staggering, impossible on FCC triangles.
results = {}
for row in read_csv("tables.csv"):
    model = row["lattice"]+"_"+row["spin"]
    n = int(row["power"])
    for tag in ("v", "vp", "w", "wp"):
        if model.startswith("fcc_") and tag.endswith("p"):
            continue
        source = row[tag]
        tol = 0.5*10**(-len(source.split(".")[1]))
        results[model, tag, n] = data[model+"_"+tag][n], source, tol

for row in references:
    key = row["model"], row["observable"], int(row["power"])
    value, target, tol = results[key]
    require(Fraction(row["source"]) == Fraction(target) and float(row["tolerance"]) == tol, key)
    if tol == 0:
        require(Fraction(value) == Fraction(target), f"Exact coefficient changed at {key}")
values = {key: float(actual) for key, (actual, _, _) in results.items()}

assert len(references)

comparisons = []
for row in references:
    actual = values[row["model"], row["observable"], int(row["power"])]
    source = float(row["source"])
    residual = actual - source
    tolerance = float(row["tolerance"])
    status = "match" if abs(residual) <= tolerance else "mismatch"
    comparisons.append(dict(row, actual=actual, residual=residual, status=status))

write_csv("comparison.csv", comparisons)
