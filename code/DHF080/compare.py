import math, csv, json
from fractions import Fraction

import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "ratio-references.csv": "9e0a9ab1884d6eeada43d5ec4b348492012297a56b2306123ab087cad07c334c",
    "reference.csv": "871b8d359ae709fd65d91c9d19160a2c929ee13e4c784b83e4820f4002ddcfd0"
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

"""Extract the effective field and pair coupling from the sector energies in Eq. (16)."""
import json
import math
from fractions import Fraction


with open("result.json", encoding="utf-8") as stream:
    data = json.load(stream)
references = read_csv("reference.csv")

require(len(data) == 6, "three sectors per spin")
values, rows = {}, []
for spin, order in [(1, 6), (2, 8)]:
    key = f"spin{spin}"
    sectors = [data[f"{spin}_{w}"] for w in ("plus", "minus", "alternating")]
    require(all(len(v) == order+1 and all(map(math.isfinite, v)) for v in sectors), key)
    for n, (p, m, a) in enumerate(zip(*sectors)):
        # p = c−h−J, m = c+h−J, a = c+J, per dimer through these orders.
        h = (m-p)/2
        pair = (2*a-p-m)/4
        if n == 0:
            require(abs(p+spin**2) < 2e-12, "dimer normalization")
        if n%2:
            require(max(map(abs, (p, m, a))) < 2e-12, (key, n, "parity"))
        if n < 4*spin:
            require(abs(h) < 2e-12, (key, n, "field onset"))
        if n < 6*spin:
            require(abs(pair) < 2e-12, (key, n, "pair onset"))
        if n%2 == 0 and n >= 4*spin:
            values[key, "field", n] = h
        if n%2 == 0 and n >= 6*spin:
            values[key, "pair", n] = pair
        rows.append(dict(spin=spin, power=n, plus=p, minus=m, alternating=a, field=h, pair=pair))
write_csv("sectors.csv", rows)

# Eqs. (19) and (21) repeat the leading information as ratios.
checks = []
for r in read_csv("ratio-references.csv"):
    key = ("spin1", "pair", 6) if r["equation"] == "19" else ("spin2", "field", 8)
    ratio = values[key]/values["spin1", "field", 4]
    residual = ratio-float(Fraction(r["source"]))
    require(abs(residual) < 2e-12 and abs(ratio-float(r["rounded"])) < 0.0005, r)
    checks.append(dict(**r, actual=ratio, residual=residual))
write_csv("ratios.csv", checks)

assert len(references)

comparisons = []
for row in references:
    actual = values[row["model"], row["observable"], int(row["power"])]
    source = float(Fraction(row["source"]))
    residual = actual - source
    tolerance = float(row["tolerance"])
    status = "match" if abs(residual) <= tolerance else "mismatch"
    comparisons.append(dict(row, actual=actual, residual=residual, status=status))

write_csv("comparison.csv", comparisons)
