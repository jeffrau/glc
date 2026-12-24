import math, csv, json
from fractions import Fraction

import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "reference.csv": "57826257856ebc05ad4afb9eb951447bc7b5757bc20dcf49419e753e41ad6612"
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

"""Recover the two harmonics of Eq. (17) and check the k=0 statement on p. 5."""
import json
import math


with open("result.json", encoding="utf-8") as stream:
    data = json.load(stream)

require(set(data) == {"uniform", "staggered", "snake"}, "Wrong dimerizations")
# q counts two-rung cells. The two folded branches have cos(k) = ±cos(pi q).
points = [[i/24] for i in range(12)]
bands = {}
for label, r in data.items():
    require(r["computed_order"] == 3, "Expected order three")
    for row in branches(r, points):
        q = row["q"][0]
        expect = math.cos(math.pi*q)
        pair = sorted(row["branches"], key=lambda b: b["energy"][1])
        for branch, sign in zip(pair, (-1, 1), strict=True):
            require(branch["multiplicity"] == 3, "Expected two triplets")
            xs = vector(branch["energy"], 3, "ladder")
            close(xs[0], 1, "bare gap")
            close(xs[1], sign*expect, "folded branch")
            bands[label, q, sign] = xs

results, checks = [], []
for name, delta in [("staggered", 0.5), ("snake", 1)]:
    def change(q, sign, n):
        return (bands[name, q, sign][n] - bands["uniform", q, sign][n]) / delta**2

    plus, minus = change(0, 1, 2), change(0, -1, 2)
    a, b = (plus+minus)/2, (plus-minus)/2
    for q, in points:
        for sign in (-1, 1):
            x = change(q, sign, 2)
            cosine = sign * math.cos(math.pi*q)
            close(x, a+b*cosine, "higher harmonic")
            checks.append(dict(model=name, q=q, cosine=cosine, correction=x, expected=cosine-1))
    results.append({("ladder", "constant", 2): a, ("ladder", "cosine", 2): b,
                    ("ladder", "change_at_zero", 3): change(0, 1, 3)})
write_csv("folded.csv", checks)
values, controls = results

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
