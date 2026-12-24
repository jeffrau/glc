import math, csv, json
from fractions import Fraction

import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "reference.csv": "7d68951c59fefd285deb774fbac66bc711f3abe562c6bd0528f740e6bbc46028"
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

"""Eqs. (B3)–(B10) at J = 1 and h = D = 0."""
import json
from fractions import Fraction as F
from math import log



def xxz_free_energy(s, a):
    # HT012 Appendix B, J=1, h=D=0. y=1/[S(S+1)].
    y = F(4, s * (s + 2))
    a = F(a)
    w1 = -F(1, 9) - a**2 / 18
    w2 = -a * y / 36
    w3 = (
        -(-128 * y + 12 + 33 * y**2) / 16200
        - a**4 * (-16 * y + 14 + y**2) / 5400
        - a**2 * (-32 * y - 72 + 27 * y**2) / 8100
    )
    w4 = -a * y * (a**2 + 2) * (-16 * y - 4 + 3 * y**2) / 6480
    w5 = (
        -(a**2) * (101120 + 203200 * y + 83481 * y**2 - 289584 * y**3 + 42174 * y**4) / 142884000
        - (-33760 - 1920 * y + 239418 * y**2 - 127872 * y**3 + 14067 * y**4) / 214326000
        - a**4 * (-16960 + 50720 * y + 30846 * y**2 - 33624 * y**3 + 4239 * y**4) / 71442000
        - a**6 * (1712 - 15408 * y + 14688 * y**2 - 2700 * y**3 + 135 * y**4) / 42865200
    )
    w6 = (
        -a * y * (1600 + 6432 * y + 51631 * y**2 - 24768 * y**3 + 2556 * y**4) / 40824000
        - a**5 * y * (-400 - 3344 * y + 9228 * y**2 - 2964 * y**3 + 243 * y**4) / 20412000
        - a**3 * y * (3200 + 19808 * y + 14719 * y**2 - 12912 * y**3 + 1584 * y**4) / 20412000
    )
    return [0, w1, w2, w3, w4, w5, w6]


def references(data):
    refs = {}
    for i, case in enumerate(data["cases"]):
        model = f"xxz_chain_{i}"
        refs[model, "free_energy", -1] = F(str(-log(case[0] + 1)))  # Entropy of a free spin.
        for n, value in enumerate(xxz_free_energy(*case)):
            refs[model, "free_energy", n] = F(value)
    return refs


def compare(result):
    with open("source.json", encoding="utf-8") as stream:
        data = json.load(stream)["data"]
    refs = references(data)
    require(len(refs) == 160, "Incomplete source data")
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
        log_z = vector(raw[label], 7, label)
        for power, value in enumerate(log_z):
            values[f"xxz_chain_{i}", "free_energy", power - 1] = -value  # F = −log Z/β.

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
