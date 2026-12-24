import math, csv, json
import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "reference.csv": "66e5f02cb2a2b23ece5a5da4d8842456a8880d670e892147a9f1a68b7b4400f3",
    "table1.csv": "ce2cf8279668a1b1cdce21c594aa7d82be6429411903a4a3dec73690fcd4780c",
    "tables2-3.csv": "2f7ce9443dd4d223a6330251d3125dc8a3ce0cfaf21169dddc8592087f730233"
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

"""Check every power in Table 1 and both entries of every Dlog Padé fit in Tables 2–3."""
import json
from fractions import Fraction

import glc


def half_unit(s):
    return 0.5 * 10**(-len(s.partition(".")[2]))


with open("result.json", encoding="utf-8") as stream:
    data = json.load(stream)
references = read_csv("reference.csv")

grades, poles = {}, []
for r in read_csv("table1.csv"):
    lattice, obs = r["lattice"], r["observable"]
    coeff = data[lattice][obs]
    source = r["coefficients"].split()
    require(len(coeff) == (8 if lattice == "square" else 7), (lattice, obs))
    for n, s in enumerate(source):
        if obs == "chi":
            value = coeff[n]
            # The first five coefficients terminate. Later entries are rounded.
            tol = 2e-12 if n <= 4 else half_unit(s)
        else:
            value = Fraction(coeff[n])
            if obs == "energy" and n == 0:
                value += 1  # Eq. (2.1) includes the identity per site.
            require(value == Fraction(s), (lattice, obs, n, value, s))
            tol = 0
        grades[lattice, obs, n] = float(value), s, tol

for r in read_csv("tables2-3.csv"):
    lattice, obs = r["lattice"], r["observable"]
    L, M = int(r["L"]), int(r["M"])
    n = L+M+1  # Dlog consumes one coefficient.
    coeff = [float(Fraction(x)) for x in data[lattice][obs][:n+1]]
    fit = glc.dlog_pade(coeff, L, M)
    roots = sorted(z.real for z in fit.poles if abs(z.imag) < 1e-10 and z.real > 0)
    require(roots, (lattice, obs, L, M))
    x = roots[0]
    residue = glc.pade_residue(fit, x).real
    exponent = -residue if obs == "chi" else residue
    poles.append(dict(**r, positive_roots=" ".join(map(str, roots)), pole=x,
                      signed_residue=residue, computed_exponent=exponent))
    for key, value in (("position", x), ("exponent", exponent)):
        grades[lattice, f"{obs}_{key}_{L}_{M}", n] = value, r[key], half_unit(r[key])
require(len(grades) == 92 and len(poles) == 24, "TF03 table coverage")
write_csv("fits.csv", poles)

for r in references:
    key = r["model"], r["observable"], int(r["power"])
    _, target, tol = grades[key]
    require(r["source"] == target and float(r["tolerance"]) == tol, key)
values = {k: v[0] for k, v in grades.items()}

assert len(references)

comparisons = []
for row in references:
    actual = values[row["model"], row["observable"], int(row["power"])]
    source = float(row["source"])
    residual = actual - source
    tolerance = float(row["tolerance"])
    status = "match" if abs(residual) <= tolerance else "mismatch"
    comparisons.append(dict(row, actual=actual, residual=residual, status=status))

write_csv("comparison.csv", comparisons)
