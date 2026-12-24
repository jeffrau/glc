import math, csv, json
from fractions import Fraction
from hashlib import sha256

# Require the original physical keys and tolerances, in any order. Source values remain testable.
inventory = {
    "reference.csv": "15888335e627e7038a3d7da2095c941f8f593a1c3639676bf8153e84dece75bb"
}
for filename, digest in inventory.items():
    with open(filename, newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    if any(None in row or not all(v and v.strip() for v in row.values()) for row in rows):
        raise ValueError(f"Incomplete reference in {filename}")
    keys = sorted(sorted((k, v) for k, v in row.items()
                         if k not in {"source", "reference", "value", "printed", "integer", "factor"})
                  for row in rows)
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

def vector(terms, order, label):
    require(len(terms) == order + 1 and all(map(math.isfinite, terms)), f'{label} requires finite coefficients through order {order}')
    return terms

def write_csv(filename, rows):
    with open(filename, 'w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)

"""Table I through order six.
Map the unordered pair basis to the table's doubled center displacement.
"""
import json


with open("result.json", encoding="utf-8") as stream:
    data = json.load(stream)

require(data["order"] == 6, "Incomplete interaction")
terms = {}
for entry in data["entries"]:
    a, b = entry["column"][2][0], entry["row"][2][0]
    r2 = 2 * entry["shift"][0] + a - b
    series = [complex(*pair) for pair in entry["coefficients"]]
    vector([abs(z) for z in series], 6, "pair interaction")
    for n, z in enumerate(series):
        key = ("tfim_chain", f"Delta2/4 ({r2},{a},{b})", n)
        require(key not in terms and abs(z.imag) <= 1e-13, f"Invalid entry {key}")
        terms[key] = z.real  # Normalized unordered pairs already give Δ₂/4.
references = read_csv("reference.csv")
expected = {(r["model"], r["observable"], int(r["power"])) for r in references}
require(all(abs(x) <= 1e-13 for k, x in terms.items() if k not in expected),
        "Unexpected nonzero interaction outside Table I")
values = {k: terms[k] for k in expected}
assert len(values) == len(references)

comparisons = []
for row in references:
    actual = values[row["model"], row["observable"], int(row["power"])]
    source = float(row["source"])
    residual = actual - source
    tolerance = float(row["tolerance"])
    status = "match" if abs(residual) <= tolerance else "mismatch"
    comparisons.append(dict(row, actual=actual, residual=residual, status=status))

write_csv("comparison.csv", comparisons)
