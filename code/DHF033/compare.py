import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "reference.csv": "bdf755f1d0d88fd3e712852e70cdc69a253239dec59d28fb3f098d7932eb1f11"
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

def hopping_sum(r, n, harmonic=None, staggered=False, flavor=0):
    terms = []
    for h in r['hopping']:
        if h['a'] == h['b'] == flavor:
            d = h['delta'][0]
            if harmonic is None or abs(d) == harmonic:
                x, y = h['coefficients'][n]
                close(y, 0, 'imaginary hopping')
                terms.append(-x if staggered and d % 2 else x)
    return math.fsum(terms)

def key(row):
    return (row['model'], row['observable'], int(row['power']))

def ladder_value(result, obs, n, *, per_cell=False, alternating=False):
    if obs == 'energy':
        return result['series']['energy_per_cell' if per_cell else 'energy_per_site']['coefficients'][n]
    if obs.startswith('dispersion '):
        return hopping_sum(result, n, harmonic=int(obs.split()[1]))
    require(obs in ('gap', 'boundary'), obs)
    return hopping_sum(result, n, staggered=(obs == 'gap') != alternating)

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

"""Table I for J₂/Jleg = 0, 0.2, 0.4, 0.6 and 0.8.
Use the order-23 vacuum energy per site and order-13 staggered gap.
"""
import json


with open("result.json", encoding="utf-8") as stream:
    data = json.load(stream)

with open("source.json", encoding="utf-8") as stream:
    metadata = json.load(stream)
orders = metadata["orders"]
require(set(data) == set(orders), "Missing or unexpected calculations")
for model, order in orders.items():
    require(data[model]["computed_order"] == order, f"Wrong order for {model}")

references = read_csv("reference.csv")
keys = [(r["model"], r["observable"], int(r["power"])) for r in references]
values = {}
for key in keys:
    model, obs, n = key
    values[key] = ladder_value(data[("vac23_" if obs == "energy" else "") + model], obs, n)

assert len(values) == len(references)

comparisons = []
for row in references:
    actual = float(values[row["model"], row["observable"], int(row["power"])])
    source = float(row["source"])
    residual = actual - source
    tolerance = float(row["tolerance"])
    status = "match" if abs(residual) <= tolerance else "mismatch"
    comparisons.append(dict(row, actual=actual, residual=residual, status=status))

write_csv("comparison.csv", comparisons)
