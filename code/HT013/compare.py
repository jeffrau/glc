import math, csv, json
from fractions import Fraction

import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "reference.csv": "be69ab917a2a8db30aa589e56ee440e2f53e2050ccc21c97b92af864aadac78b"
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

def vector(terms, order, label):
    require(len(terms) == order + 1 and all(map(math.isfinite, terms)), f'{label} requires finite coefficients through order {order}')
    return terms

def write_csv(filename, rows):
    with open(filename, 'w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)

"""Eq. (3) at J = 1."""
import json
from fractions import Fraction as F
from math import log



def xyz_free_energy(s, delta, anis, h, d):
    # HT013, Eq. (3), J = 1, u = 1/[S(S+1)], x = delta^2, a = Delta,
    # b = h^2. Retain the entire printed polynomial through free energy beta^3.
    u = F(4, s * (s + 2))
    x, a, b, d = F(delta) ** 2, F(anis), F(h) ** 2, F(d)
    w0 = d / 3
    w1 = -x / 9 - a**2 / 18 - b / 6 - F(1, 9) + (u / 30 - F(2, 45)) * d**2
    w2 = (
        u * a * (x - 1) / 36
        + (-u / 30 + F(2, 45)) * d * b
        + (u / 45 - F(4, 135)) * d * (1 + x - a**2)
        + a * b / 9
        + (u**2 / 126 - 4 * u / 315 + F(8, 2835)) * d**3
    )
    w3 = (
        (-(u**2) / 5400 + 2 * u / 675 - F(7, 2700)) * a**4
        + (-(u**2) / 300 + 8 * u / 2025 + F(2, 225)) * a**2 * (1 + x)
        + (u**2 / 900 + 64 * u / 2025 - F(1, 25)) * x
        + (-11 * u**2 / 5400 + 16 * u / 2025 - F(1, 1350)) * (1 + x**2)
        + (u / 60 + F(2, 135)) * b
        + (-(u**2) / 84 + 2 * u / 105 - F(4, 945)) * b * d**2
        + (-3 * u**2 / 700 + 8 * u / 1575 + F(4, 4725)) * d**2 * (1 + x)
        + (-u / 540 + F(2, 135)) * x * b
        + (u / 90 - F(7, 135)) * a**2 * b
        + (u / 360 + F(1, 180)) * b**2
        + (2 * u / 45 - F(8, 135)) * a * b * d
        + (u**3 / 360 - 97 * u**2 / 18900 + 8 * u / 4725 + F(4, 14175)) * d**4
        + (-16 * u**2 / 1575 + 88 * u / 4725 - F(32, 4725)) * a**2 * d**2
    )
    return [w0, w1, w2, w3]


def references(data):
    refs = {}
    for i, case in enumerate(data["cases"]):
        model = f"xyz_chain_{i}"
        refs[model, "free_energy", -1] = F(str(-log(case[0] + 1)))  # Entropy of a free spin.
        for n, value in enumerate(xyz_free_energy(*case)):
            refs[model, "free_energy", n] = F(value)
    return refs


def compare(result):
    with open("source.json", encoding="utf-8") as stream:
        data = json.load(stream)["data"]
    refs = references(data)
    require(len(refs) == 30, "Incomplete source data")
    reference_rows = read_csv("reference.csv")
    for row in reference_rows:
        key = row["model"], row["observable"], int(row["power"])
        require(refs[key] == F(row["source"]), f"Source conversion changed for {key}")

    raw = result
    values = {}
    expected = [",".join(map(str, [f"{s/2:g}", *params])) for s, *params in data["cases"]]
    if set(raw) != set(expected):
        expected = [",".join(map(str, case)) for case in data["cases"]]
    require(set(raw) == set(expected), "Unexpected spins or couplings")
    for i, label in enumerate(expected):
        log_z = vector(raw[label], 4, label)
        for power, value in enumerate(log_z):
            values[f"xyz_chain_{i}", "free_energy", power - 1] = -value  # F = −log Z/β.

    assert len(reference_rows)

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
