import math, csv, json
from fractions import Fraction

import math, csv, json
import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "reference.csv": "b0b006a84e1c279221df3271b8822bc5a17c65504991d204929e33506948eec4"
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


def coefficients(r, obs):
    s = r['series'][obs + '_per_site']
    derivative = r['backend'] == 'high_temperature' and obs in ('energy', 'observable', 'susceptibility')
    order = r['computed_order'] - derivative
    if s['known_order'] != order or len(s['coefficients']) != order + 1:
        raise ValueError(f'Missing powers of {obs}')
    return s['coefficients']

"""Table 2. Evaluate Padé approximants after removing g₀ and the exchange factor squared."""
import csv
import glc
import json
import numpy as np
from numpy.polynomial import chebyshev as cheb

with open("result.json") as f:
    data = json.load(f)
with open("reference.csv") as f:
    rows = list(csv.DictReader(f))

estimates = []
for sample in data:
    radius = sample["radius"]
    nodes = sample["nodes"]
    traces = np.array(sample["traces"])
    coefficients = []
    for i in range(10):
        # Site subtraction at fixed temperature precedes conversion to exchange powers.
        c = traces[:, -1, i]
        c0 = traces[0, 0, i]
        fit = cheb.chebfit(nodes, c-c0, len(nodes)-1)
        poly = cheb.cheb2poly(fit)[:7] / radius**np.arange(7)
        assert abs(poly[1]) < 1e-8
        poly[0] = c0
        coefficients.append(poly)
    estimates.append(coefficients)
for row in rows:
    index = [55,58,62,66,70,76,82,88,96,104].index(int(row["model"]))
    L, M = map(int, row["observable"].split("/"))
    order = int(row["power"])
    assert L+M+2 == order
    values = []
    for series in estimates:
        c = series[index]
        pade = glc.pade(c[2:order+1].tolist(), L, M)
        values.append(c[0] + pade.evaluate(1))
    actual = values[-1]
    delta = actual - float(row["source"])
    status = "match" if abs(delta) <= float(row["tolerance"]) else "mismatch"
    row.update(actual=actual, residual=delta, status=status, grid_change=abs(actual-values[0]))

with open("comparison.csv","w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0])
    writer.writeheader()
    writer.writerows(rows)
