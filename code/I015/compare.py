import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "reference.csv": "78bba669268251ee66c8d4b2c4484bed9f8e7c2d391770bed9936f99295dffb8"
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


from collections import defaultdict
from math import fsum
import glc
import csv, json
from fractions import Fraction

with open("result.json") as f:
    data = json.load(f)
with open("reference.csv") as f:
    targets = list(csv.DictReader(f))

values = {}
result = glc.Result(data)
assert result.order == 8 and result["auxiliary_field"] == [4]
# Each cosine harmonic collects the full reflection orbit of its hopping.
terms = defaultdict(list)
for (a, b, (u, v, z)), series in result.hopping.items():
    assert a == b == z == 0
    m, n = abs(u+v), abs(u-v)
    for r, v in enumerate(series):
        assert abs(v.imag) < 2e-13
        if n <= r and m+n <= 2*r:
            terms[r, m, n].append(v.real)
        else:
            assert abs(v.real) < 2e-13
for (r, m, n), orbit in terms.items():
    size = (2 if m else 1)*(2 if n else 1)
    assert len(orbit) == size and max(orbit)-min(orbit) < 1e-12
    values["spiral_dm", f"c_{m}_{n}", r] = fsum(orbit)

results = []
for row in targets:
    k = row["model"], row["observable"], int(row["power"])
    actual = values[k]
    delta = actual - float(Fraction(row["source"]))
    status = "match" if abs(delta) <= float(row["tolerance"]) else "mismatch"
    results.append(dict(row, actual=actual, residual=delta, status=status))

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=results[0])
    writer.writeheader()
    writer.writerows(results)
