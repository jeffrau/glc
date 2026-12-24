import math, csv, json
from fractions import Fraction

import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "reference.csv": "321b71b3bddf0cfad7710e2fb56c76fa8ee945e1860470a7f9edd55987ea13af"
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

"""Connected sixth moments and their occupation polynomials, Eqs. (8)–(11), (16)–(17)."""
import json, csv
from collections import defaultdict
from fractions import Fraction
import numpy as np

with open("result.json") as f:
    data = json.load(f)
terms = defaultdict(lambda: np.zeros((8,2), dtype=np.int64))
for key, graph in data.items():
    edges = json.loads(key)
    n = len(graph["sites"][0])
    w = np.zeros((4**len(edges), 8, n, 2), dtype=np.int64)
    for mask, values in graph["moments"].items():
        # For integer G each Pauli commutator contributes an integer.
        # Two external spin-½ operators leave an overall factor 1/4.
        raw = 4*np.array(values)
        assert np.max(abs(raw-np.rint(raw))) < 1e-6
        w[int(mask)] = np.rint(raw).astype(np.int64)
    for bit in range(2*len(edges)):
        # Invert the binary occupation grid to subtract all proper subsets.
        ids = np.arange(len(w))
        on = ids[(ids >> bit) & 1 == 1]
        w[on] -= w[on ^ (1 << bit)]
    for mask, weight in enumerate(w):
        used = [e for b,e in enumerate(edges) if (mask >> (2*b)) & 3]
        if len(set().union(*used)) != n:
            continue
        planar = sum((mask >> (2*b)) & 1 for b in range(len(edges)))
        axial = mask.bit_count()-planar
        for sites in graph["sites"]:
            for j, (x,y,z) in enumerate(sites):
                if x >= y >= z >= 0:
                    harmonic = f"{x}{y}{z}"
                    # Independent signs produce one cosine for each nonzero coordinate.
                    a = weight[:,j] * 2**sum(v>0 for v in [x,y,z])
                    # Repeated occurrences of the same switch count only once.
                    terms["site",harmonic,n,0] += a
                    terms["shared",harmonic,len(used),0] += a
                    terms["split",harmonic,planar,axial] += a
V = np.vander(np.arange(-3,5),7,increasing=True)
result = {}
for (model,h,p,q), values in terms.items():
    coeff = np.rint(np.linalg.solve(V[:7],values[:7])).astype(np.int64)
    assert np.array_equal(V @ coeff, values)  # Includes the independent G = 4 check.
    for power, pair in enumerate(coeff):
        for k, v in zip("xz", pair):
            result[f"{model},{k},{h}",f"{power},{p},{q}"] = Fraction(int(v),4)
with open("reference.csv") as f:
    rows = list(csv.DictReader(f))
for row in rows:
    actual = result.pop((row["model"],row["observable"]))
    diff = actual-Fraction(row["source"])
    row.update(actual=str(actual),residual=str(diff),status="match" if not diff else "mismatch")
assert not any(result.values())
with open("comparison.csv","w",newline="") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0])
    writer.writeheader()
    writer.writerows(rows)
