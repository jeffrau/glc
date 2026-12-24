import math, csv, json
import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "reference.csv": "05d7992556087346726f42b1b6956be633e813942801d7e10edf37ac3e3889f1"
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

def key(row):
    return (row['model'], row['observable'], int(row['power']))

import csv, json

with open("result.json") as f:
    data = json.load(f)
with open("reference.csv") as f:
    targets = list(csv.DictReader(f))

import glc
curves = {}
for key, record in data.items():
    if key == "cells":
        continue
    r = glc.NLCEResult(record)
    curves[key] = r, {t:j for j,t in enumerate(r.temperatures)}

import math
from fractions import Fraction
from functools import lru_cache
with open("weights.json") as f:
    weights = json.load(f)
with open("geometry.json") as f:
    vacancy_index = {t:j for j,t in enumerate(json.load(f)["temperatures"])}
series = {}
for key,(r,index) in curves.items():
    axis = "x" if "x6" in key else "z"
    series[key,"X"] = r.susceptibility(axis)
    series[key,"S"] = r.entropy()
    series[key,"C"] = r.heat_capacity()

increments = {obs: series["iso8",obs].increments for obs in ("S","C","X")}
cumulative = {key: curve.values for key, curve in series.items()}

@lru_cache(None)
def multipliers(pct,n):
    # Subcluster subtraction and site-vacancy probabilities, per three-site cell.
    c = Fraction(pct, 100)
    powers = [c**k for k in range(18)]
    out = []
    for order, key, coefficients in weights:
        if order <= n:
            w = sum(a*b for a,b in zip(coefficients,powers) if a)
            if w:
                out.append((key, float(w/3)))
    return out

def quenched(obs,n,pct,t):
    # Remove each clean order weighted as if its 2k+1 sites were distinct.
    # Residual polynomials restore shared sites, vacancies and disconnected pieces.
    p = 1-pct/100
    j = curves["iso8"][1][t]
    baseline = [p**(2*k+1)*v[j] for k,v in enumerate(increments[obs][:n+1])]
    h = vacancy_index[t]
    return math.fsum(baseline + [w*data["cells"][g][obs][h] for g,w in multipliers(pct,n)])

results = []
for row in targets:
    key, obs, n = row["model"], row["channel"], int(row["power"])
    r, index = curves[key]
    j = index[float(row["temperature"])] if row["temperature"] else None

    t = float(row["temperature"])
    if row["parameter"]:
        actual = quenched(obs, n, int(row["parameter"]), t)
    elif obs == "powder":
        z = key.replace("x6","z8")
        actual = (2*cumulative[key,"X"][n][j]+cumulative[z,"X"][n][curves[z][1][t]])/3
    else:
        actual = cumulative[key,obs][n][j]

    actual = float(actual)
    residual = actual - float(row["source"])
    status = "match" if abs(residual) <= float(row["tolerance"]) else "mismatch"
    results.append(dict(row, actual=actual, residual=residual, status=status))

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=results[0])
    writer.writeheader()
    writer.writerows(results)
