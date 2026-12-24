import math, csv, json
from fractions import Fraction

import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "pair-reference.csv": "f0306716342bff02c75ca8fc341e393e49a7b368fe057346bda04d5e7e08353d",
    "sites24-reference.csv": "de17495db5e4ebb25d917c2d66a15a29f7bcd0d3d42afb74ed3b3795be8134dd"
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

def write_csv(filename, rows):
    with open(filename, 'w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)

def check_sites24():
    import csv, json, glc, math
    from fractions import Fraction as F
    with open("result.json") as f:
        data = json.load(f)["sites24"]
    references = read_csv("sites24-reference.csv")
    values = {}
    gap=glc.Result(data).band_series([0,0,0]).coefficients
    assert len(gap)==25 and not any(gap[1::2])
    for n in range(0,25,2):values['square_spin_flip','gap',n]=gap[n]

    comparisons=[]
    for row in references:
        key = row['model'], row['observable'], int(row['power'])
        a = values.pop(key)
        # Test the authors' stated five-digit truncation toward zero.
        from decimal import Decimal, ROUND_DOWN
        raw = Decimal(str(a))
        if raw: a = float(raw.quantize(Decimal(1).scaleb(raw.adjusted()-4),rounding=ROUND_DOWN))
        delta = float(a) - float(F(row['source']))
        status = 'match' if abs(delta) <= float(row['tolerance']) else 'mismatch'
        comparisons.append(dict(row,actual=a,residual=delta,status=status))
    assert not values
    write_csv("sites24-comparison.csv", comparisons)


check_sites24()

def check_pair():
    import csv, json, glc, math
    from fractions import Fraction as F
    with open("result.json") as f:
        data = json.load(f)["pair"]
    references = read_csv("pair-reference.csv")
    values = {}
    pair=data['isolated_pair']
    point,=pair['momenta']
    assert point['q']==[0,0] and pair['known_order']==10
    lo=min(point['poles'],key=lambda p:p['energy'][4])
    assert lo['splitting_order']==4 and lo['status']=='bound'
    for n in (0,4,6,8,10):values['square','bound_gap',n]=lo['energy'][n]

    comparisons=[]
    for row in references:
        key = row['model'], row['observable'], int(row['power'])
        a = values.pop(key)
        # Test the authors' stated five-digit truncation toward zero.
        from decimal import Decimal, ROUND_DOWN
        raw = Decimal(str(a))
        if raw: a = float(raw.quantize(Decimal(1).scaleb(raw.adjusted()-4),rounding=ROUND_DOWN))
        delta = float(a) - float(F(row['source']))
        status = 'match' if abs(delta) <= float(row['tolerance']) else 'mismatch'
        comparisons.append(dict(row,actual=a,residual=delta,status=status))
    assert not values
    write_csv("pair-comparison.csv", comparisons)


check_pair()
