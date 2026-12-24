import math, csv, json
from fractions import Fraction

import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "reference.csv": "003affc3b3e7f7170db07ebf0da76c6294fe04cd57b96cabb11e983c2a420217"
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


def basis(nodes):
    out = [[Fraction(1)]]
    for x in nodes[:-1]:
        p = out[-1]
        out.append([a - Fraction(x) * b for a, b in zip([Fraction(0)] + p, p + [Fraction(0)], strict=True)])
    return out

def newton(nodes, values):
    """Newton divided differences, retaining exact ratios of the returned floats."""
    terms = list(map(Fraction, values))
    if len(nodes) < len(terms):
        raise ValueError('Insufficient interpolation nodes')
    for step in range(1, len(terms)):
        for j in range(len(terms) - 1, step - 1, -1):
            terms[j] = (terms[j] - terms[j - 1]) / (Fraction(nodes[j]) - Fraction(nodes[j - step]))
    return terms

def monomials(nodes, values):
    p = newton(nodes, values)
    c = [Fraction(0)] * len(p)
    for row, a in zip(basis(nodes), p):
        for i, v in enumerate(row):
            c[i] += v * a
    return c

def require(condition, message):
    if not condition:
        raise ValueError(message)

def interpolate(nodes, values):
    require(len(nodes) == len(values) > 0, 'Incomplete polynomial data')
    return monomials(nodes, values)

def key(row):
    return (row['model'], row['observable'], int(row['power']))

"""Use reflection symmetry to expand cos(r K) as a polynomial in cos K."""
import csv
import json
from fractions import Fraction as F
from itertools import combinations_with_replacement
from math import prod

def interpolate(points):
    coeff = [F(0)]*len(points)
    for z, v in points.items():
        p = [v]
        for w in points:
            if w != z:
                p = [(a-w*b)/(z-w) for a,b in zip([0]+p,p+[0])]
        coeff = [a+b for a,b in zip(coeff,p)]
    return coeff

with open("result.json") as f:
    data = json.load(f)
with open("reference.csv") as f:
    rows = list(csv.DictReader(f))

cos = [[1],[0,1]]
for j in range(2,7):
    cos.append([2*a-b for a,b in zip([0]+cos[-1],cos[-2]+[0,0])])

def harmonic(d, spin, ratio, powers):
    x = F(spin)*(F(spin)+1)/3
    terms = data[f"{d},{spin},{ratio}"]
    total = F(0)
    for key, value in terms.items():
        disp = list(map(int,key))
        if all(i >= p for i,p in zip(disp,powers)):
            total += F(str(value))*prod((2 if i else 1)*cos[i][p] for i,p in zip(disp,powers))
    return total / x**2

printed = {(r["model"],r["observable"]) for r in rows}
values = {}
for d in (1,2,3):
    degree = 6 if d == 1 else 3
    ratios = range(-3,4) if d == 1 else [0]
    for p in combinations_with_replacement(range(degree+1), d):
        if sum(p) > degree:
            continue
        label = "cos"+"".join(map(str,p[::-1]))
        coeff = {F(s)*(F(s)+1)/3: interpolate({t:harmonic(d,s,t,p[::-1]) for t in ratios})
                 for s in (.5,1.5,2)}
        for n in range(len(ratios)):
            for k, v in enumerate(interpolate({x:w[n] for x,w in coeff.items()}),2):
                model = f"X{k},T{n}" if d==1 else f"{d}D,X{k}"
                if v or (model,label) in printed:
                    values[model,label] = v
        # Independently test spin 1 and, on the chain, an unused exchange ratio.
        for t in ([0,4] if d==1 else [0]):
            predicted = sum(values.get((f"X{k},T{n}" if d==1 else f"{d}D,X{k}",label),0)
                            * F(2,3)**(k-2)*t**n for k in range(2,5) for n in range(len(ratios)))
            observed = harmonic(d,1,t,p[::-1])
            assert abs(predicted-observed) < F(1,10**7)*max(1,abs(observed))

assert set(values) == {(r["model"], r["observable"]) for r in rows}
for r in rows:
    actual = values[r["model"], r["observable"]]
    residual = actual - F(r["source"])
    r.update(actual=actual, residual=residual, status="match" if residual==0 else "mismatch")
with open("comparison.csv","w",newline="") as f:
    writer = csv.DictWriter(f,fieldnames=rows[0])
    writer.writeheader()
    writer.writerows(rows)
