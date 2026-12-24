import math, csv, json
from fractions import Fraction

import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "reference.csv": "dd19e55b5b09906d29c9f1114356ed55422e71cc8ae1508ea6576a297a95061b"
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

"""Recover both tables in powers of longitudinal exchange."""
import csv
import json
from fractions import Fraction

with open("result.json") as f:
    data = json.load(f)
with open("reference.csv") as f:
    rows = list(csv.DictReader(f))

nodes = range(-5, 6)

def polynomial(values):
    # Newton differences on consecutive integers, converted to ordinary powers.
    terms = list(map(Fraction, values))
    for d in range(1, len(nodes)):
        for j in range(len(nodes)-1, d-1, -1):
            terms[j] = (terms[j] - terms[j-1])/d
    for i in range(len(nodes)-2, -1, -1):
        for j in range(i, len(nodes)-1):
            terms[j] -= nodes[i]*terms[j+1]
    return terms

values = {}
for r in (0, 1):
    for n in range(0 if r == 0 else 2, 11, 2):
        # Spin rather than Pauli probes give a factor 1/4.
        grid = [4 * data[str(z)][r][n] for z in nodes]
        assert all(v.is_integer() and abs(v) < 2**53 for v in grid)
        terms = polynomial(grid)
        assert sum(c*6**j for j,c in enumerate(terms)) == 4*data["6"][r][n]
        for j,c in enumerate(terms):
            if c:
                assert j <= n and j % 2 == r
                values[str(r), f"z{j}x{n-j}", n] = c / 4

for row in rows:
    key = row["model"], row["observable"], int(row["power"])
    actual = values.pop(key)
    diff = actual - Fraction(row["source"])
    row.update(actual=str(actual), residual=str(diff), status="match" if not diff else "mismatch")
assert not values

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0])
    writer.writeheader()
    writer.writerows(rows)
