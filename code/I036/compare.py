import math, csv, json
from fractions import Fraction

import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "reference.csv": "7243a88593773f6f7dea28095885757646cceb06a757300c80b53c4b18430670"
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


from math import fsum
from statistics import median
import re
import glc
import csv, json

with open("result.json") as f:
    data = json.load(f)
with open("reference.csv") as f:
    targets = list(csv.DictReader(f))

def square(bands, label, n):
    # The spin-one sublattice carries the lower branch. Convert diagonal cell
    # translations to Cartesian displacements and add the full reflection orbit.
    channel = int(label.startswith("omega-") or "minus" in label)
    orbit = sorted(map(int, re.findall(r"\d+", label)))
    terms = []
    for hop in bands:
        u, v, _ = hop["delta"]
        if orbit and sorted([abs(u+v), abs(u-v)]) != orbit:
            continue
        if hop["a"] == hop["b"] == channel:
            real, imag = hop["coefficients"][n]
            assert abs(imag) < 1e-12
            terms.append(real)
    assert terms
    return fsum(terms)

def continuation(terms, x):
    assert all(abs(v)<1e-12 for v in terms[1::2])
    a = glc.Series(terms[::2])
    trials, accepted = {}, []
    for m in range(1,a.order):
        n = a.order-m
        if abs(m-n)>3:
            continue
        fit = a.pade(m,n)
        poles = [p.real for p in fit.poles if abs(p.imag)<1e-8 and 0<p.real<=1]
        trials[f"{m}/{n}"] = {"poles":poles, "value":fit.evaluate(x*x)}
        if not poles:
            accepted.append(fit.evaluate(x*x))
    return median(accepted), json.dumps(trials)

results = []
for row in targets:
    r = data[row["model"]]
    obs, n = row["observable"], int(row["power"])
    fits = ""
    if row["x"]:
        terms = r[obs.split("_")[-1]]
        assert n == len(terms)-1
        actual, fits = continuation(terms, float(row["x"]))
    elif obs in ("energy","M1"):
        actual = r[obs][n]
    elif row["model"] == "ferri_square":
        actual = square(r["magnons"], obs, n)
    else:
        actual = r["magnons"][int(obs=="omega+")]["energy"][n]
    delta = actual-float(row["source"])
    status = "ungraded" if row["x"] else "match" if abs(delta)<=float(row["tolerance"]) else "mismatch"
    results.append(dict(row, actual=actual, residual=delta, status=status, fits=fits))

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=results[0])
    writer.writeheader()
    writer.writerows(results)
