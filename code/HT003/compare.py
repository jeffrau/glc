import math, csv, json
from fractions import Fraction

import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "reference.csv": "52a892e23483ba11f4be0a43c09579b055e7fb26427ef11994411ad28c9256c3"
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

"""Equations (3b), (4), Section III and the ten Table I patterns."""
import json
from fractions import Fraction

import glc

# Section III, square lattice. z = 4, p1 = p3 = 0, p2 = 2.
# Table I columns s2, q2, 3*l1, 9*l2 (including the printed minus in row one).
geometry = [(-2, 1, -3, -9), (2, 1, 0, 3), (2, 1, 1, 7), (6, 1, 1, 7), (0, -1, -1, -5),
            (0, -1, 0, -1), (0, -1, 1, 7), (-2, 1, -1, -9), (-2, 1, 0, -1), (-2, 1, 1, 7)]


def printed(X, case):
    z, p = 4, 2
    s, q, a, b = geometry[case-1]
    common = -45 + 150*z*X - 60*X + 60*X**2
    terms = {
        ("C2", 0): Fraction(2, 3), ("C2", 1): -1,
        ("C2", 2): Fraction(4, 45)*(-10*s*p*X**2-20*z*X-12*X**2+8*X+12),
        ("C4", 2): Fraction(2, 225)*(100*q*p*X**2+40*z*X*(X-2)-68*X**2+32*X+33),
        ("C2", 3): Fraction(2, 81)*(common-20*p*(1-2*s)*X**2),
        ("C4", 3): Fraction(4, 405)*(common-100*p*q*X**2),
    }
    for axis, sin2 in (("z", 0), ("x", 1)):
        terms[axis+"2", 2] = z*X/45*(8*X+9+(20*a*X-12*X-1)*sin2)
        terms[axis+"2", 3] = z*X/1350*(-8*(27+33*X+8*X**2) + sin2*(
            9+136*X+336*X**2-100*a*(8*z*X+1)*X+400*b*X**2))
    return terms


with open("result.json", encoding="utf-8") as stream:
    data = json.load(stream)
references = read_csv("reference.csv")

results = {}
for spin in (0.5, 1, 1.5):
    X = Fraction(spin)*(Fraction(spin)+1)
    for case in range(1, 11):
        tag = f"{spin}_{case}"
        samples = {}
        for D in (0, 1, -1, 2):
            raw = data[f"{tag}_{D}"]
            samples[D] = {"C": [3*c/(8*float(X)**2) for c in raw["C"][2:]]}
            for axis in ("z", "x"):
                # Eq. (3b) inverts the normalized susceptibility, after dividing by beta.
                chi = glc.Series([3*v/float(X) for v in raw[axis][1:]])
                samples[D][axis] = chi.reciprocal().coefficients
        for (obs, n), ref in printed(X, case).items():
            base, one, rev, two = (samples[d][obs[0]][n] for d in (0, 1, -1, 2))
            require(abs(one-rev) < 1e-8, (tag, obs, n))
            quartic = (two-base-4*(one-base))/12
            actual = quartic if obs[1] == "4" else one-base-quartic
            results[tag, obs, n] = actual, ref, 2e-9

for row in references:
    key = row["model"], row["observable"], int(row["power"])
    value, target, tol = results[key]
    require(Fraction(row["source"]) == Fraction(target) and float(row["tolerance"]) == tol, key)
    if tol == 0:
        require(Fraction(value) == Fraction(target), f"Exact coefficient changed at {key}")
values = {key: float(actual) for key, (actual, _, _) in results.items()}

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
