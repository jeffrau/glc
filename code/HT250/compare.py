import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "reference.csv": "8271cb3ae9c5486a6fcf09a1a1fa717570f5ee75aa2c356539272c76f6d921a6"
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


"""Tables 1 and 2, R = J₂/J₁, k = 2βJ₁. Exact printed fractions."""
import csv
import json
from fractions import Fraction

from collections import Counter
import numpy as np

F = Fraction
with open("result.json") as f:
    raw = json.load(f)

def traces(row):
    return (np.array(list(map(F,row[q]))) for q in ("pressure","variance"))

pressure, variance = traces(raw["square"])
bond_pressure, bond_variance = traces(raw["bonds"]["1"])
pressure -= 4*bond_pressure  # Two bonds per site, two sites per isolated pair.

# Each bond contributes 1 + t σᵢσⱼ, with t = tanh(k J/(2J₁)).
# Only overlaps of distinct factors in log P and 2Q/P require a correction.
# P sums even bond sets. Q sums sets with two odd vertices (unordered pair).
def shift(edges, u):
    return frozenset((x+u, y+u) for x,y in edges)

def sites(edges):
    return {v for e in edges for v in e}

# Connected even or two-odd sets admit a closed or open Euler trail.
# Deduplicate translations and all traversals, retaining distinct orientations.
even, opened = set(), set()
def trails(v, edges):
    n = len(edges)
    if n and (not v or n <= 7):
        start = min(sites(edges), key=lambda z: (z.real,z.imag))
        (opened if v else even).add(shift(edges, -start))
    if n < 7 or (n < 10 and n + abs(v.real) + abs(v.imag) <= 10):
        for d in (1,1j,-1,-1j):
            e = (v,v+d) if d in (1,1j) else (v+d,v)
            if e not in edges:
                trails(v+d, edges | {e})

trails(0, frozenset())

def touching(a,b):
    for u in {x-y for x in sites(a) for y in sites(b)}:
        yield shift(b,u)

def overlap(*sets):
    counts = Counter(e for edges in sets for e in edges)
    return tuple(sorted(counts.values()))

# Through k¹¹, log P needs at most two nonempty even sets (minimum size 4).
# The variance needs one open and up to two even sets. Disconnected pieces
# in Q or P cancel one half per vertex-disjoint pair in the ordered triple.
free, chi = Counter(), Counter()
for a in even | opened:
    for loop in even:
        n = len(a) + len(loop)
        if n > 11:
            continue
        for b in touching(a,loop):
            if a & b:
                if a in even:
                    free[overlap(a,b)] -= F(1,2)
                else:
                    chi[overlap(a,b)] -= 2
            if a in opened and n <= 7:
                for other in even:
                    if n + len(other) <= 11:
                        for c in touching(a|b,other):
                            # Two loop orders when only b touches a.
                            factor = 2 if not sites(a) & sites(c) else 1 + bool(sites(b) & sites(c))
                            chi[overlap(a,b,c)] += factor

def mul(a,b):
    return np.convolve(a,b)[:12]

def powers(x):
    p = [np.array([F(1)] + [F(0)]*11)]
    for _ in range(11):
        p.append(mul(p[-1], x))
    return p

predictions = {}
for r in (1,2,4,10):
    # Isolated pair variance = 1+t. Hold each bond fixed across all its uses.
    left = bond_variance.copy()
    _, right = traces(raw["bonds"][str(r)])
    left[0] = right[0] = F(0)
    moments = [(x+y)/2 for x,y in zip(powers(left),powers(right))]
    mean = powers(moments[1])
    # Re-expand the square result at the mean t, then replace repeated
    # bond factors (E t)^j by E(t^j) for each shared edge.
    effective = powers(sum(2*mean[j]/j for j in range(1,12,2)))
    series = {}
    for obs, base, weights in (("a", pressure, free), ("b", variance, chi)):
        result = sum(v*x for v,x in zip(base,effective))
        for counts, weight in weights.items():
            joint = mean[0]
            for j in counts:
                joint = mul(joint, moments[j])
            result += weight * (joint - mean[sum(counts)])
        series[obs] = result
    predictions[f"R={r}"] = series

with open("reference.csv") as f:
    rows = list(csv.DictReader(f))

expected = {(f"R={r}", obs, p) for r in (1,2,4,10)
            for obs in ("a","b") for p in (range(4,11,2) if obs=="a" else range(1,12))}
for row in rows:
    model, obs, p = row["model"], row["observable"], int(row["power"])
    expected.remove((model, obs, p))
    value = predictions[model][obs][p]
    difference = value - Fraction(row["source"])
    assert Fraction(row["tolerance"]) == 0
    row.update(actual=value, residual=difference, status="mismatch" if difference else "match")
assert not expected
with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0])
    writer.writeheader()
    writer.writerows(rows)
