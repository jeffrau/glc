import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "reference.csv": "dff2697e6755cbff8c8bc9088960da460a067735e4bcda74d1129126a61616d9"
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

import csv, json, math
from fractions import Fraction
def close(x, y, label, tol=2e-13):
    require(math.isfinite(x) and math.isfinite(y) and (abs(x - y) <= tol * (1 + abs(y))), f'{label} differs ({x} versus {y})')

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

"""Check the on-dimer energy and the diagonal hopping of one triplon."""
import json
from fractions import Fraction


with open("result.json", encoding="utf-8") as stream:
    data = json.load(stream)
references = read_csv("reference.csv")

require(data["computed_order"] == 10, "Expected order ten")
require(len(data["excitation_flavors"]) == 6, "Two triplets expected")
series = {}
for h in data["hopping"]:
    a, b = h["a"], h["b"]
    if a != b:
        continue
    key = a, tuple(h["delta"])
    require(key not in series, "Duplicate hopping")
    series[key] = [complex(*z) for z in h["coefficients"]]

values = {}
for obs, deltas in [("mu0", [(0, 0, 0)]),
                    ("t2", [(0, 1, 0), (0, -1, 0), (1, -1, 0), (-1, 1, 0)])]:
    for n in range(11):
        samples = [series[a, d][n] for a in range(6) for d in deltas]
        value = samples[0].real
        for z in samples:
            close(z.imag, 0, "Imaginary hopping")
            close(z.real, value, "Triplet or direction disagreement")
        values["orthogonal_dimers", obs, n] = value

comparisons = []
for row in references:
    actual = values[row["model"], row["observable"], int(row["power"])]
    source = float(Fraction(row["source"]))
    residual = actual - source
    tolerance = float(row["tolerance"])
    status = "match" if abs(residual) <= tolerance else "mismatch"
    comparisons.append(dict(row, actual=actual, residual=residual, status=status))

write_csv("comparison.csv", comparisons)
