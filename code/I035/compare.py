import math, csv, json
from fractions import Fraction

import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "reference.csv": "2f3e6ea17d7b28be09eb106bfa17bae03f8a1961ee94e100a550dc47b631a10b"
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


def require(condition, message):
    if not condition:
        raise ValueError(message)

def branches(result, points, **kwargs):
    import glc
    bands = glc.Result(result).band_branches(points, **kwargs)
    require(len(bands) == len(points), 'Incomplete momentum grid')
    for b, q in zip(bands, points):
        require(b['q'][:len(q)] == q and b['known_order'] == result['computed_order'], f'Missing band series at {q}')
    return bands

def key(row):
    return (row['model'], row['observable'], int(row['power']))

import glc
import csv, json

with open("result.json") as f:
    data = json.load(f)
with open("reference.csv") as f:
    targets = list(csv.DictReader(f))

branches = data[0]["branches"]
assert len(branches) == 4

# α(π, 0) and β(0, 0) both fold to Γ. Use branches 0 and 2 in perturbative order.
values = {}
for name, i in [("alpha", 0), ("beta", 2)]:
    gap = glc.Series(branches[i]["energy"])
    dlog = gap.derivative() / gap
    biased = glc.Series([-1, 1] + [0]*(gap.order-2)) * dlog
    for n in range(1, 6):
        for m in range(max(0, n-2), n+3):
            key = f"{name} [{m}/{n}]"
            if m+n+1 <= gap.order:
                # Use the pole nearest λ = 1 and retain the real parts of both entries.
                fit = gap.dlog_pade(m, n)
                pole = min(fit.poles, key=lambda p: abs(p-1))
                values[key, "pole", m+n+1] = pole.real
                values[key, "residue", m+n+1] = glc.pade_residue(fit, pole).real
            if 1 < m+n <= gap.order:
                # The biased column evaluates (λ − 1) E′/E at λ = 1.
                values[key, "biased", m+n] = biased.pade(m, n-1).evaluate(1).real


results = []
for row in targets:
    key = row["model"], row["observable"], int(row["power"])
    actual = values[key]
    delta = actual - float(row["source"])
    status = "match" if abs(delta) <= float(row["tolerance"]) else "mismatch"
    results.append(dict(row, actual=actual, residual=delta, status=status))

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=results[0])
    writer.writeheader()
    writer.writerows(results)
