import math, csv, json
from fractions import Fraction

import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "af-reference.csv": "848d2207503b1c1f2a8ef1f64d7db3da250d8e822cda8b2f72d39747be09f0f3",
    "base-reference.csv": "70f49d2aa65adc7bc344fc57fc73c74688c4fc9f2cbc2d85488b0c3af48297e1",
    "zero-reference.csv": "a53167fcf9f58633134f72c09e43329157d531b9336788d99430a7426281aee2"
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


def branches(result, points, **kwargs):
    import glc
    bands = glc.Result(result).band_branches(points, **kwargs)
    require(len(bands) == len(points), 'Incomplete momentum grid')
    for b, q in zip(bands, points):
        require(b['q'][:len(q)] == q and b['known_order'] == result['computed_order'], f'Missing band series at {q}')
    return bands

def vector(terms, order, label):
    require(len(terms) == order + 1 and all(map(math.isfinite, terms)), f'{label} requires finite coefficients through order {order}')
    return terms

def key(row):
    return (row['model'], row['observable'], int(row['power']))

def read_csv(filename):
    with open(filename, encoding='utf-8', newline='') as stream:
        return list(csv.DictReader(stream))

def require(condition, message):
    if not condition:
        raise ValueError(message)

def triplets(result, points):
    energies = []
    for b in branches(result, points):
        branch, = b['branches']
        require(branch['multiplicity'] == 3, 'Expected an isolated triplet')
        energies.append(vector(branch['energy'], b['known_order'], 'triplet'))
    return energies

def write_csv(filename, rows):
    with open(filename, 'w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)

def check_base():
    """Tables I and II, in powers of J/J⊥.
    Read the two triangular bilayer gaps through order nine.
    """
    import json


    with open("result.json", encoding="utf-8") as stream:
        data = json.load(stream)["base"]

    orders = {'dhf091_gap': 9}
    require(set(data) == set(orders), "Missing or unexpected calculations")
    for model, order in orders.items():
        require(data[model]["computed_order"] == order, f"Wrong order for {model}")

    references = read_csv("base-reference.csv")
    keys = [(r["model"], r["observable"], int(r["power"])) for r in references]
    values = {}
    points = [[0, 0], [2/3, -1/3]]
    zero, af = triplets(data["dhf091_gap"], points)
    for key in keys:
        _, obs, n = key
        values[key] = {"gap_zero": zero, "gap_af": af}[obs][n]

    assert len(references)

    comparisons = []
    for row in references:
        actual = float(values[row["model"], row["observable"], int(row["power"])])
        source = float(row["source"])
        residual = actual - source
        tolerance = float(row["tolerance"])
        status = "match" if abs(residual) <= tolerance else "mismatch"
        comparisons.append(dict(row, actual=actual, residual=residual, status=status))

    write_csv("base-comparison.csv", comparisons)


check_base()

def check_zero():
    import csv, json, glc, math
    from fractions import Fraction as F
    with open("result.json") as f:
        data = json.load(f)["zero"]
    references = read_csv("zero-reference.csv")
    values = {}
    # The field on each layer has magnitude 1/2. The real cosine projection at Q has mean square 1/2.
    a=glc.Result(data).static_response().susceptibility.coefficients
    assert len(a)==10
    for n,v in enumerate(a):values['triangular_bilayer','chi_zero',n]=v/4

    comparisons=[]
    for row in references:
        key = row['model'], row['observable'], int(row['power'])
        a = values.pop(key)
        delta = float(a) - float(F(row['source']))
        status = 'match' if abs(delta) <= float(row['tolerance']) else 'mismatch'
        comparisons.append(dict(row,actual=a,residual=delta,status=status))
    assert not values
    write_csv("zero-comparison.csv", comparisons)


check_zero()

def check_af():
    import csv, json, glc, math
    from fractions import Fraction as F
    with open("result.json") as f:
        data = json.load(f)["af"]
    references = read_csv("af-reference.csv")
    values = {}
    # The field on each layer has magnitude 1/2. The real cosine projection at Q has mean square 1/2.
    a=glc.Result(data).static_response().susceptibility.coefficients
    assert len(a)==8
    for n,v in enumerate(a):values['triangular_bilayer','chi_af',n]=v/2

    comparisons=[]
    for row in references:
        key = row['model'], row['observable'], int(row['power'])
        a = values.pop(key)
        delta = float(a) - float(F(row['source']))
        status = 'match' if abs(delta) <= float(row['tolerance']) else 'mismatch'
        comparisons.append(dict(row,actual=a,residual=delta,status=status))
    assert not values
    write_csv("af-comparison.csv", comparisons)


check_af()
