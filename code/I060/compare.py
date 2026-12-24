import math, csv, json
from fractions import Fraction

import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "reference.csv": "27c93ade6f1aaaf567ec091de64b983ecc17d539b0621a268c14c934020e0f7c"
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

import csv
import json
import math
import glc

with open("result.json") as f:
    data = json.load(f)
with open("reference.csv") as f:
    rows = list(csv.DictReader(f))

from statistics import median

def estimate(series, m, n):
    fit = series.dlog_pade(m, n)
    # Verify the rational identity through the last derivative coefficient.
    derivative = (series.derivative()/series).coefficients
    for k in range(len(derivative)):
        left = sum(d*derivative[k-i] for i,d in enumerate(fit.denominator) if i <= k)
        right = fit.numerator[k] if k <= m else 0
        assert abs(left-right) < 1e-8
    for pole in fit.poles:
        if abs(pole.imag) < 1e-10 and 0 <= pole.real <= 1:
            return None
    def integrate(count):
        integral = sum(fit.evaluate((k+.5)/count) for k in range(count))/count
        return series.coefficients[0]*math.exp(integral)
    value = integrate(16384)
    assert abs(value-integrate(8192)) < 1e-7
    return value

for row in rows:
    key = row["model"].split("_")[1]
    s = glc.Result(data[key]).expectation("moment")
    assert s.order == int(row["power"]) == 11
    # λ = 1−(1−δ)². Each Dlog fit uses all eleven powers.
    u = s.compose(glc.Series([0, 2, -1] + [0]*9))
    estimates = [estimate(u, i, 10-i) for i in (4,5,6)]
    value = median(t for t in estimates if t is not None)
    row.update(dlog46=estimates[0], dlog55=estimates[1], dlog64=estimates[2])
    row.update(actual=value, residual=value-float(row["source"]), status="ungraded")

with open("comparison.csv", "w", newline="") as f:
    out = csv.DictWriter(f, fieldnames=rows[0])
    out.writeheader()
    out.writerows(rows)
