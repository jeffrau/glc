import math, csv, json
from fractions import Fraction
from hashlib import sha256

# Require the original physical keys and tolerances, in any order. Source values remain testable.
inventory = {
    "reference.csv": "47386670f2bdf672ecbb906e6356d24794554b8127a82dddf742404275b3d044"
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

"""Eq. (15). Ladder energy per spin in powers of Jleg/Jrung. The linear term is omitted."""
import json


with open("result.json", encoding="utf-8") as stream:
    data = json.load(stream)

orders = {'rung_y0_5': 23}
values = {}
require(set(data) == set(orders), "Missing or unexpected model")
for model, order in orders.items():
    require(data[model]["computed_order"] == order, f"Wrong order for {model}")

references = read_csv("reference.csv")
for row in references:
    model, obs, n = row["model"], row["observable"], int(row["power"])
    name = "rung_y0_5"  # The isotropic member of the ladder family.
    values[model, obs, n] = series_value(data[name], obs, n)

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
