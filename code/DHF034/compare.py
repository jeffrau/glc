import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "reference.csv": "6fa556b402f87cca5081d6ab45184ac023b0cc2c0ccf199c102b74022249bbe3"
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

import math, csv, json
from fractions import Fraction

def key(row):
    return (row['model'], row['observable'], int(row['power']))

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

"""Eq. (18) for the chain and Eqs. (20)–(21) for the square lattice."""
import json
from fractions import Fraction as F



def cosine(q, harmonic=1):
    # All source points have integer quarter turns.
    require(4*q == round(4*q), "Expected a multiple of π/2")
    return (1, 0, -1, 0)[round(4*q*harmonic) % 4]


def exact_ising(order, cosine):
    # Published Eq. (18) gives (1-lambda^2)^(1/4)/(4 Lambda).
    # 1/Lambda is the Legendre generating function. Retain exact rationals.
    legendre = [F(1), F(cosine)]
    for n in range(2, order+1):
        legendre.append(((2*n-1)*cosine*legendre[n-1]-(n-1)*legendre[n-2])/n)
    numerator = [F(0)]*(order+1)
    numerator[0] = 1
    coefficient = F(1)
    for m in range(1, order//2+1):
        coefficient *= -(F(1,4)-(m-1))/m
        numerator[2*m] = coefficient
    xx = [sum(numerator[j]*legendre[n-j] for j in range(n+1))/4 for n in range(order+1)]
    yy = [xx[n]-(2*cosine*xx[n-1] if n else 0)+(xx[n-2] if n>=2 else 0)
          for n in range(order+1)]
    return xx, yy, numerator


def references(data):
    refs = {}
    for i, q in enumerate(data["chain"]):
        xx, yy, _ = exact_ising(10, cosine(q[0]))
        for probe, series in [("Sz", xx), ("Sy", yy)]:
            for n, value in enumerate(series):
                refs["tfim_chain_probe", f"{probe} weight q{i}", n] = value

    # Square lattice, Eqs. (20)–(21) in reciprocal-cell coordinates.
    for i, (a, b, _) in enumerate(data["square"]):
        x, y = cosine(a), cosine(b)
        x2, y2 = cosine(a, 2), cosine(b, 2)
        u = x + y
        gap = [2, -2*u, 2-u*u, F(u*(5-2*u*u), 2), F(6+14*u*u-5*u**4, 4)]
        weight = [F(1, 4), F(u, 4), F(12*x*y + 3*(x2+y2), 16),
                  F(15*u + 30*(x2*y + x*y2) + 5*(cosine(a, 3) + cosine(b, 3)), 32)]
        for n, value in enumerate(gap):
            refs["tfim_sq_probe", f"energy q{i}", n] = F(value)
        for n, value in enumerate(weight):
            refs["tfim_sq_probe", f"Sz weight q{i}", n] = value
    return refs


def compare(result):
    with open("source.json", encoding="utf-8") as stream:
        data = json.load(stream)["data"]
    refs = references(data)
    require(len(refs) == 111, "Incomplete source data")
    reference_rows = read_csv("reference.csv")
    for row in reference_rows:
        key = row["model"], row["observable"], int(row["power"])
        require(refs[key] == F(row["source"]), f"Source conversion changed for {key}")

    raw = result
    values = {}
    for grid, model, order in [("chain", "tfim_chain_probe", 10), ("square", "tfim_sq_probe", 4)]:
        for i, (q, point) in enumerate(zip(data[grid], raw[grid], strict=True)):
            require(point["q"] == q, f"Wrong momentum for {grid} q{i}")
            probes = {entry["name"]: entry for entry in point["probes"]}
            require(len(point["probes"]) == len(probes) == 3, "Incomplete or duplicate probes")
            for label in (("Sz", "Sy") if grid == "chain" else ("Sz",)):
                weight = vector(probes[label]["total_weight_series"]["coefficients"], order, label)
                for n in range(11 if grid == "chain" else 4):
                    values[model, f"{label} weight q{i}", n] = weight[n]

    for i, (q, band) in enumerate(zip(data["square"], raw["bands"], strict=True)):
        require(band["q"] == q, "Weight and energy momenta differ")
        for n, value in enumerate(vector(band["series"]["coefficients"], 4, "square gap")):
            values["tfim_sq_probe", f"energy q{i}", n] = value

    assert len(values) == len(reference_rows)

    comparisons = []
    for row in reference_rows:
        actual = values[row["model"], row["observable"], int(row["power"])]
        source = float(F(row["source"]))
        residual = actual - source
        tolerance = float(row["tolerance"])
        status = "match" if abs(residual) <= tolerance else "mismatch"
        comparisons.append(dict(row, actual=actual, residual=residual, status=status))

    write_csv("comparison.csv", comparisons)


with open("result.json", encoding="utf-8") as stream:
    result = json.load(stream)
compare(result)
