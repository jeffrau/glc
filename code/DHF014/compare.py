import math, csv, json
from fractions import Fraction
from hashlib import sha256

# Require the original physical keys and tolerances, in any order. Source values remain testable.
inventory = {
    "reference.csv": "2b09e719c2c43eb74026bb8fe568d7fe813524ff909d278768fec0a1787b7aeb"
}
for filename, digest in inventory.items():
    with open(filename, newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    if any(None in row or not all(v and v.strip() for v in row.values()) for row in rows):
        raise ValueError(f"Incomplete reference in {filename}")
    keys = sorted(sorted((k, v) for k, v in row.items()
                         if k not in {"source", "reference", "value", "printed", "integer", "factor"})
                  for row in rows)
    if sha256(json.dumps(keys).encode()).hexdigest() != digest:
        raise ValueError(f"Changed reference keys or allowances in {filename}")


def close(x, y, label, tol=2e-13):
    require(math.isfinite(x) and math.isfinite(y) and (abs(x - y) <= tol * (1 + abs(y))), f'{label} differs ({x} versus {y})')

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

"""Tables I and III. Néel series at J/J′ = 1.25 and 1.4."""
import json
from fractions import Fraction as F



def references(data):
    refs = {}
    for i, ratio in enumerate(data["ratios"]):
        model = f"orthogonal_j_{i}"
        for label in ("energy", "observable"):
            table = data[label]
            for n in range(13):
                refs[model, label, n] = F(table[i][n])
    return refs


def compare(result):
    with open("source.json", encoding="utf-8") as stream:
        data = json.load(stream)["data"]
    refs = references(data)
    require(len(refs) == 52, "Incomplete source data")
    reference_rows = read_csv("reference.csv")
    for row in reference_rows:
        key = row["model"], row["observable"], int(row["power"])
        require(refs[key] == F(row["source"]), f"Source conversion changed for {key}")

    values = {}
    require(set(result) == set(map(str, data["ratios"])), "Wrong coupling ratios")
    for i, ratio in enumerate(data["ratios"]):
        model = f"orthogonal_j_{i}"
        for name, label in (("energy", "energy"), ("moment", "observable")):
            xs = vector(result[str(ratio)][name], 10, f"{model} {label}")
            for n, value in enumerate(xs):
                values[model, label, n] = value


    reference_rows = [r for r in reference_rows if int(r["power"]) <= 10]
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
