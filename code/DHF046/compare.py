import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "reference.csv": "93de44bd35875ccbb4ab38559a722277d6ac5ab4fd4c2f7e717823b6f1a01f62"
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

import math, csv, json
from fractions import Fraction

def close(x, y, label, tol=2e-13):
    require(math.isfinite(x) and math.isfinite(y) and (abs(x - y) <= tol * (1 + abs(y))), f'{label} differs ({x} versus {y})')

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

"""Table I, J⊥ = 1.
Select Γ branches by their slopes and degeneracies before reading Table I.
"""
import json
from fractions import Fraction


with open("result.json", encoding="utf-8") as stream:
    result = json.load(stream)

labels = {"AA": {3: "gap"}, "AB": {3: "gap"}, "AC": {1: "gap_x", 2: "gap_yz"}}
values = {}
require(result.keys() == labels.keys(), "Changed stackings")
for name, group in labels.items():
    run = result[name]
    band = run["gamma"]
    require(band["q"] == [0, 0] and band["known_order"] == 9, "Wrong momentum or order")
    series = {"energy": vector(run["energy"], 9, name)}
    seen = set()
    for branch in band["branches"]:
        xs = vector(branch["energy"], 9, "Γ gap")
        close(xs[0], 1, "Bare dimer gap")
        close(abs(xs[1]), 0.5, "Splitting")
        m = branch["multiplicity"]
        lower = xs[1] < 0  # Lower branch for positive K.
        require(m in group and (lower, m) not in seen, "Unexpected branch")
        seen.add((lower, m))
        if lower:
            series[group[m]] = xs
    require(len(seen) == 2 * len(group), "Incomplete lower or upper multiplet")
    for label, xs in series.items():
        for n, x in enumerate(xs):
            values["kitaev_" + name, label, n] = x

references = read_csv("reference.csv")
assert len(values) == len(references)

comparisons = []
for row in references:
    actual = values[row["model"], row["observable"], int(row["power"])]
    source = float(Fraction(row["source"]))
    residual = actual - source
    tolerance = float(row["tolerance"])
    status = "match" if abs(residual) <= tolerance else "mismatch"
    comparisons.append(dict(row, actual=actual, residual=residual, status=status))

write_csv("comparison.csv", comparisons)
