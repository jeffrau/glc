import math, csv, json
from fractions import Fraction

import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "reference.csv": "a6280c023dd187d1c617eddf2ed5ccdfa6209456031048c1490acd53d86bccff"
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


def basis(nodes):
    out = [[Fraction(1)]]
    for x in nodes[:-1]:
        p = out[-1]
        out.append([a - Fraction(x) * b for a, b in zip([Fraction(0)] + p, p + [Fraction(0)], strict=True)])
    return out

def key(row):
    return (row['model'], row['observable'], int(row['power']))

import csv
import json
import math

import numpy as np

with open("result.json") as f:
    data = json.load(f)
with open("reference.csv") as f:
    rows = list(csv.DictReader(f))


def energies(record):
    assert record["known_order"] == 3
    low, high = record["branches"]
    assert low["multiplicity"] == high["multiplicity"] == 1
    assert low["energy"][0] < high["energy"][0]
    return np.array(high["energy"]), np.array(low["energy"])


def harmonics(points):
    assert [p["q"] for p in points] == [[j/24] for j in range(13)]
    # A cubic exchange path travels at most three bonds. Use k = 0, π to
    # find the first cosine, and the entire grid to check for longer hops.
    k = np.arange(13) * math.pi / 12
    basis = np.cos(np.outer(k, range(4)))
    values = []
    for p in points:
        high, low = energies(p)
        values.append([high, high-low])
    result = {}
    for name, branch in zip(["energy", "transition"], np.array(values).transpose(1, 0, 2)):
        coeff, _, rank, _ = np.linalg.lstsq(basis, branch, rcond=None)
        assert rank == 4 and abs(basis @ coeff - branch).max() < 2e-12
        assert abs((branch[0]-branch[-1])/2 - coeff[1] - coeff[3]).max() < 2e-12
        for j, series in enumerate(coeff):
            result[name+"_"+str(j)] = series
    return result

actual = {}
for model, sign in [("FM", "-1"), ("AFM", "1")]:
    for name, series in harmonics(data[sign]).items():
        for n, value in enumerate(series):
            actual[model, name, n] = value

for row in rows:
    key = row["model"], row["observable"], int(row["power"])
    value = float(actual[key])
    delta = value - float(row["source"])
    assert math.isfinite(delta)
    status = "match" if abs(delta) <= float(row["tolerance"]) else "mismatch"
    row.update(actual=value, residual=delta, status=status)

with open("comparison.csv", "w", newline="") as f:
    out = csv.DictWriter(f, fieldnames=rows[0])
    out.writeheader()
    out.writerows(rows)
