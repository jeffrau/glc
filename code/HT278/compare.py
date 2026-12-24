import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "reference.csv": "e0034500184737d8bfa50e9b97c7eb7e5c3fc188624d0816db41321f8a7d2c02"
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


def require(condition, message):
    if not condition:
        raise ValueError(message)

"""XXZ free energy and the proposed corrections to Eq. (6.5).
Eqs. (4.1), (4.4), (6.5) on printed p. 38 for the last equation.
"""
import json
from fractions import Fraction

import csv
def require(test, reason):
    if not test: raise ValueError(reason)

with open("result.json", encoding="utf-8") as stream:
    data = json.load(stream)

rows = {(j, Fraction(z), h): [list(map(Fraction, v)) for v in series] for j, z, h, series in data}
require(len(rows) == len(data) == 20, "field grid")
for (j, z, h), (log_z, d2, d4) in rows.items():
    # Independent polynomial on p. 11 of Rojas et al., after Eq. (48).
    beta = -j * j * (1 + z * z / 2) - Fraction(h * h, 2)
    square = z * (j * h * h - j**3)
    cube = (
        j**4 * (Fraction(1, 2) + 2 * z * z / 3 + z**4 / 12)
        + j * j * h * h * (1 - z * z)
        + Fraction(h**4, 12)
    )
    require(log_z == [0, 0, -beta, -square, -cube], "corrected free energy")
    require(d2 == [0, 0, 1, -2 * j * z, -2 * j * j * (1 - z * z) - h * h], "second derivative")
    require(d4 == [0, 0, 0, 0, -2], "fourth derivative")


# f = −log Z/β. Divide the field derivatives by 2! or 4!.
def coefficient(z, beta, field=0, j=1):
    return -rows[j, z, 0][field // 2][beta + 1] / {0: 1, 2: 2, 4: 24}[field]


# Interpolate even powers of z and use a second J to isolate the J z h² term.
a, b = Fraction(1, 2), Fraction(3, 4)
slope = (coefficient(a, 3) - coefficient(0, 3)) / a**2
fourth = ((coefficient(b, 3) - coefficient(0, 3)) / b**2 - slope) / (b * b - a * a)
z1, z2 = coefficient(a, 2, 2) / a, coefficient(a, 2, 2, 2) / a
terms = {
    1: {
        "J2": coefficient(0, 1),
        "J2_z2": (coefficient(a, 1) - coefficient(0, 1)) / a**2,
        "h2": coefficient(0, 1, 2),
    },
    2: {"J3_z": coefficient(a, 2) / a, "z_h2": 2 * z1 - z2, "J_z_h2": z2 - z1},
    3: {
        "J4": coefficient(0, 3),
        "J4_z2": slope - a * a * fourth,
        "J4_z4": fourth,
        "J2_h2": coefficient(0, 3, 2),
        "J2_z2_h2": (coefficient(a, 3, 2) - coefficient(0, 3, 2)) / a**2,
        "h4": coefficient(0, 3, 4),
    },
}
reference = list(csv.DictReader(open("reference.csv")))
with open("comparison.csv","w") as f:
    w = csv.DictWriter(f,list(reference[0])+["actual","residual","status"])
    w.writeheader()
    for row in reference:
        a = terms[int(row["power"])][row["observable"]]
        diff = a-Fraction(row["source"])
        w.writerow(dict(row, actual=a, residual=diff, status="mismatch" if diff else "match"))
