import math, csv, json
from fractions import Fraction

import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "reference.csv": "8b8f9b66a3de5148281ed3561e754fee0677ad4cc554a9b9ecf79aad707403c6"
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


def branches(result, points, **kwargs):
    import glc
    bands = glc.Result(result).band_branches(points, **kwargs)
    require(len(bands) == len(points), 'Incomplete momentum grid')
    for b, q in zip(bands, points):
        require(b['q'][:len(q)] == q and b['known_order'] == result['computed_order'], f'Missing band series at {q}')
    return bands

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

"""Eqs. (10), (12)–(15), in powers of J′/J.
Recover plateau fields at two offsets and compare Figs. 1–3.
"""
import json
import math


FIELDS = {
    "p2": {"gap": (0, .125)},
    "p3": {"lower": (.5, .375), "upper": (1, 1.125)},
    "p4": {"gap": (0, .125), "lower": (.875, 1), "upper": (1.5, 1.375)},
    "inv3": {"lower": (.25, .375), "upper": (.75, .625)},
    "inv4": {"lower": (.25, .375), "upper": (.75, .625)},
}
RATIOS = (0, .5, 1, 2)


def branches_at_gap(name, result, states):
    p = result["physical_spins_per_cell"]
    q = [.5 if p % 2 else 0]
    band, = branches(result, [q])
    levels = band["branches"]
    n = result["computed_order"]
    if (band["q"][:1] != q or band["known_order"] != n
            or sum(b["multiplicity"] for b in levels) != states
            or any(len(b["energy"]) != n+1 or not all(map(math.isfinite, b["energy"])) for b in levels)):
        raise ValueError(f"Incomplete DHF055 excitation space for {name}")
    return [b["energy"] for b in levels]


def saturation_checks(results):
    rows = []
    for p in (2, 3, 4):
        for i, r in enumerate(RATIOS):
            name = f"sat_{p}_{i}"
            result = results[name]
            gap = branches_at_gap(name, result, p)[0]
            actual = result["input"]["model"]["field"][2] - sum(gap)
            expected = {2: 1+r, 3: .75+.5*r+.25*math.sqrt(9-4*r+4*r*r),
                        4: 1+.5*(r+math.sqrt(2-2*r+r*r))}[p]
            if abs(actual-expected) > 2e-13:
                raise ValueError(f"DHF055 saturation field at p={p}, J'/J={r}")
            rows.append(dict(p=p, ratio=r, actual=actual, reference=expected))
    write_csv("dhf055_saturation.csv", rows)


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
saturation_checks(data)
series = {}
for model, cols in FIELDS.items():
    for obs, fields in cols.items():
        for i, h in enumerate(fields):
            name = f"{model}_{obs}_{i}"
            states = 3 if h == 0 else 1
            if model.startswith("inv"):
                states = int(model[-1])-1
            gap = branches_at_gap(name, data[name], states)[0]
            xs = [-x if obs == "lower" else x for x in gap]
            xs[0] += h
            series[model, obs, i] = xs
        for n, (x, y) in enumerate(zip(series[model, obs, 0], series[model, obs, 1], strict=True)):
            if abs(x-y) > 2e-13*(1+abs(x)):
                raise ValueError(f"DHF055 field dependence for {model} {obs} at {n}")
for p in (3, 4):
    name = f"mixed_{p}"
    bands = branches_at_gap(name, data[name], p-1)
    if len(bands) != p-1:
        raise ValueError(f"DHF055 missing field-split branches at p={p}")
    for obs, gap, sign in (("lower", bands[0], -1), ("upper", bands[-1], 1)):
        for n, x in enumerate(series[f"inv{p}", obs, 0]):
            if abs(x - sign*gap[n] - (.5 if n == 0 else 0)) > 2e-13*(1+abs(x)):
                raise ValueError(f"DHF055 degenerate-space check failed at p={p}, {obs}, {n}")
controls = {}
for key in keys:
    model, obs, n = key
    values[key] = series[model, obs, 0][n]
    controls[key] = series[model, obs, 1][n]
rows = []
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
