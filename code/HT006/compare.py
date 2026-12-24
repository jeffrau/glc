import math, csv, json
from fractions import Fraction

import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "reference.csv": "7cea99ed7d5d4d93c93de2ff0344eba9b3980a4060df83a44bf9afd70bdf5f28"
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


def vector(terms, order, label):
    require(len(terms) == order + 1 and all(map(math.isfinite, terms)), f'{label} requires finite coefficients through order {order}')
    return terms

def read_csv(filename):
    with open(filename, encoding='utf-8', newline='') as stream:
        return list(csv.DictReader(stream))

def require(condition, message):
    if not condition:
        raise ValueError(message)

def series_value(result, observable, power):
    """Read a complete native per-spin series in its ordinary Taylor convention."""
    series = result['series'][observable + '_per_site']
    derivative = result['backend'] == 'high_temperature' and observable in ('energy', 'observable', 'susceptibility')
    order = result['computed_order'] - int(derivative)
    require(series['known_order'] == order, f'Wrong known order for {observable}')
    require(0 <= power <= order, f'Missing {observable} at order {power}')
    return vector(series['coefficients'], order, observable)[power]

def write_csv(filename, rows):
    with open(filename, 'w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)

"""Tables I–IV. Per-spin series for the random and uniform Heisenberg chains."""
import json


with open("result.json", encoding="utf-8") as stream:
    data = json.load(stream)

orders = {'chain_1_-1': 12,
          'chain_2_-1': 9,
          'chain_2_1': 9,
          'heisenberg_chain': 15,
          'random_chain_1': 7,
          'random_chain_2': 7}
values = {}
require(set(data) == set(orders), "Missing or unexpected model")
for model, order in orders.items():
    require(data[model]["computed_order"] == order, f"Wrong order for {model}")

references = read_csv("reference.csv")
for row in references:
    model, obs, n = row["model"], row["observable"], int(row["power"])
    values[model, obs, n] = series_value(data[model], obs, n)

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
