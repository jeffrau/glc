import math, csv, json
from fractions import Fraction

import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "reference.csv": "157839de1fbe20ebb75d561681cee629898309ab1db831927b3205a2ebaa45ac"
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

"""Divide the finite-cluster grand traces, subtract subclusters, then invert density."""
import csv, json
from math import exp
import numpy as np
from fractions import Fraction

with open("result.json") as f:
    data = json.load(f)
def trace(name,n):
    logz, variance = np.array(data[name])
    return np.exp(n*logz), variance

z2, v2 = trace("pair",2)
def cluster(name, n, edges, density):
    # Empty, singleton, pair and triple subsets. A nonbonded pair has trace 4.
    d1 = 2*n
    free = 4*(n*(n-1)//2 - edges)
    d2 = edges*z2 + free
    y2 = 2*(edges*z2*(1 if density else v2) + free) - d1*d1
    y3 = -d1*(y2+d2)
    if n == 3:
        z, v = trace(name,n)
        y3 += n*z*(1 if density else v)
    return np.array([y2,y3])

def bulk(density):
    one = cluster("",1,0,density)
    pair = cluster("pair",2,1,density) - 2*one
    path = cluster("path",3,2,density) - 3*one - 2*pair
    triangle = cluster("triangle",3,3,density) - 3*one - 3*pair
    return one + 6*pair + 42*path + 8*triangle

b2,b3 = bulk(False)
n2,n3 = bulk(True)
a2 = (b2-n2)/4
a3 = (b3-n3-4*n2*a2)/8
coefficients = {"a":[a2,a3], "b":[b2,b3]}
with open("reference.csv") as f:
    rows = list(csv.DictReader(f))
for row in rows:
    model, observable, n = row["model"], row["observable"], int(row["power"])
    value = float(coefficients[observable][n-2][10-int(model)])
    expected = Fraction(row["source"])
    tol = Fraction(row["tolerance"])
    if tol == 0:
        value = Fraction(value)
        residual = value - expected
    else:
        value = float(Fraction(value))
        residual = value - float(expected)
    row.update(actual=str(value), residual=str(residual),
               status="match" if abs(residual) <= tol else "outside")
with open("comparison.csv", "w", newline="") as f:
    out = csv.DictWriter(f, fieldnames=rows[0])
    out.writeheader()
    out.writerows(rows)
