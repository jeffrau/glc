import math, csv, json
from fractions import Fraction

import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "reference.csv": "5b53cd3ced370938821a563076d00d14d06b4a64308c85c734bd56ac9610ab27"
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

"""Full spatial and Fourier moment tables.
Tables I–II, pp. 23–24.
"""
import json
from math import comb


with open("result.json", encoding="utf-8") as stream:
    data = json.load(stream)

values = {}
for p in range(9):
    correlations = [row[p] for row in data[: p + 1]]
    for j, v in enumerate(correlations):
        values["chain", f"r{j}", 2 * p] = v
    require(correlations[0] + 2 * sum(correlations[1:]) == int(p == 0), "uniform moment")
    for m in range(1, p + 1):
        values["chain", f"X{m}", 2 * p] = (-1) ** m * sum(
            correlations[j] * (2 * j * comb(j + m, 2 * m) // (j + m)) for j in range(m, p + 1)
        )
values["chain", "X0", 0] = data[0][0]

references = read_csv("reference.csv")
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
